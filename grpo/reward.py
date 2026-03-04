import asyncio
import math
import os
import time
from typing import List, Dict, Any, Optional
from google import genai
from google.genai.types import GenerateContentConfig
from config import GRPOConfig
from utils import get_logger

logger = get_logger(__name__)


class GeminiJudge:
    def __init__(self, config: GRPOConfig, tokenizer=None):
        self.config = config
        self.tokenizer = tokenizer

        # Initialize client with required API key
        if not config.gemini_api_key:
            raise RuntimeError(
                "Gemini API key is required. Set it in GRPOConfig or GEMINI_API_KEY environment variable.")

        # Allow env override if set
        self.api_key = os.environ.get("GEMINI_API_KEY", config.gemini_api_key)

        # Configure generation for deterministic output and logprobs
        self.generation_config = GenerateContentConfig(
            temperature=float(self.config.temperature),  # Allow tuning while default remains deterministic
            response_logprobs=True,
            logprobs=5,  # Get top 5 to find Yes/No if not top 1
            response_mime_type="application/json",
            response_schema={
                "type": "STRING",
                "enum": ["Yes", "No"]
            }
        )

        # Store detailed scoring info for the last batch (for verbose logging)
        self.last_batch_details = []

        # Criterion prompts
        self.criterion_prompts = {
            'accuracy': "accuracy of facts",
            'completeness': "completeness of coverage",
            'clarity': "clarity of expression"
        }

    def _create_prompt(self, question: str, reference: str, candidate: str, criterion: str = 'accuracy') -> str:
        """Construct the evaluation prompt."""
        criterion_question = self.criterion_prompts.get(
            criterion,
            f"Is the generated answer {criterion}?"
        )

        return f"""You are an expert evaluator tasked with assessing assistant responses based on specific principles. Below is a question asked by a user, a golden answer that contains all necessary information and generated answer by a model. Your task is to judge whether the Generated answer adheres to the specified principle.

Question: {question}
Golden answer: {reference}
Generated answer: {candidate}
Principle: {criterion_question}

Your task:
1. Judge whether the Generated answer adheres to the principle above.
2. Answer only Yes or No.
Do NOT output anything after the line that contains the final judgment."""

    async def _get_score_async(self, client, sem, question: str, reference: str, candidate: str, criterion: str) -> Dict[str, Any]:
        """
        Get score for a single completion asynchronously.
        Returns dict with score and detailed info.
        """
        prompt = self._create_prompt(question, reference, candidate, criterion)

        async with sem:
            try:
                # Use the async generate_content method from the client
                response = await client.aio.models.generate_content(
                    model=self.config.gemini_model,
                    contents=prompt,
                    config=self.generation_config
                )

                # Extract logprobs
                if not response.candidates or not response.candidates[0].logprobs_result:
                    logger.warning("No logprobs returned from Gemini.")
                    return {
                        "score": 0.0,
                        "logprob_yes": None,
                        "logprob_no": None,
                        "decision": "No",
                        "response_text": "No response"
                    }

                candidate_obj = response.candidates[0]
                logprobs_result = candidate_obj.logprobs_result

                log_p_yes = None
                log_p_no = None
                judge_text = ""

                if candidate_obj.content and candidate_obj.content.parts:
                    judge_text = candidate_obj.content.parts[0].text

                # 1. Search chosen tokens
                if hasattr(logprobs_result, 'chosen_candidates') and logprobs_result.chosen_candidates:
                    for chosen in logprobs_result.chosen_candidates:
                        token_lower = chosen.token.strip().lower().strip('"')
                        if token_lower == 'yes' and log_p_yes is None:
                            log_p_yes = chosen.log_probability
                        elif token_lower == 'no' and log_p_no is None:
                            log_p_no = chosen.log_probability

                # 2. Search alternatives (top_candidates)
                if hasattr(logprobs_result, 'top_candidates') and logprobs_result.top_candidates:
                    for token_candidates in logprobs_result.top_candidates:
                        if hasattr(token_candidates, 'candidates'):
                            for alt in token_candidates.candidates:
                                token_lower = alt.token.strip().lower().strip('"')
                                if token_lower == 'yes' and log_p_yes is None:
                                    log_p_yes = alt.log_probability
                                elif token_lower == 'no' and log_p_no is None:
                                    log_p_no = alt.log_probability

                # Calculate reward
                if log_p_yes is not None and log_p_no is not None:
                    score = log_p_yes - log_p_no
                    decision = judge_text.strip()
                else:
                    # Missing logprobs - treat as failure/neutral or 0
                    score = 0.0
                    decision = "Unknown"

                return {
                    "score": score,
                    "logprob_yes": log_p_yes,
                    "logprob_no": log_p_no,
                    "decision": decision,
                    "response_text": judge_text
                }

            except Exception as e:
                logger.error(f"Gemini API error: {e}")
                return {
                    "score": 0.0,
                    "logprob_yes": None,
                    "logprob_no": None,
                    "decision": "Error",
                    "response_text": str(e)
                }

        return {
            "score": 0.0,
            "logprob_yes": None,
            "logprob_no": None,
            "decision": "Unknown",
            "response_text": "Unknown error"
        }

    def _compute_length_penalty(self, candidate: str) -> float:
        """Compute length penalty reward."""
        if not self.tokenizer:
            return 0.0

        answer_tokens = len(self.tokenizer.encode(candidate))
        threshold = self.config.length_threshold

        if answer_tokens <= threshold:
            return 0.0
        else:
            # Linear penalty: -1 for every 50 tokens over threshold
            excess_tokens = answer_tokens - threshold
            penalty = -(excess_tokens / 50.0)
            return penalty

    def compute_rewards(self, prompts: List[List[Dict[str, str]]], completions: List[List[Dict[str, str]]], **kwargs) -> List[float]:
        """
        Compute rewards for a batch of completions.
        Stores detailed info in self.last_batch_details.
        """
        # DEBUG: Log what TRL is actually passing
        logger.debug("compute_rewards called with:")
        logger.debug(f"  prompts type: {type(prompts)}, length: {len(prompts) if isinstance(prompts, list) else 'N/A'}")
        logger.debug(f"  prompts[0] type: {type(prompts[0]) if prompts else 'N/A'}")
        logger.debug(f"  completions type: {type(completions)}, length: {len(completions) if isinstance(completions, list) else 'N/A'}")
        logger.debug(f"  completions[0] type: {type(completions[0]) if completions else 'N/A'}")
        if completions and isinstance(completions[0], str):
            logger.debug(f"  completions[0] sample: {completions[0][:100]}")

        # Extract reference answers
        references = kwargs.get("answer")
        if not references:
            logger.error("No reference answers provided to compute_rewards")
            return [0.0] * len(completions)

        # Extract questions from prompts
        # TRL may pass prompts as either:
        # 1. List of message dicts (if we pass raw messages)
        # 2. Formatted strings (if TRL applies chat template)
        questions = []
        for p in prompts:
            if isinstance(p, str):
                # GRPO/GRPOTrainer applies chat template and passes formatted string
                # We need to extract the question from the formatted prompt
                # The question is in the user message, which comes after system and before assistant
                # Format: "<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n{QUESTION}<|im_end|>\n<|im_start|>assistant\n"
                try:
                    # Find the user message content
                    user_start = p.find("<|im_start|>user\n")
                    if user_start >= 0:
                        user_start += len("<|im_start|>user\n")
                        user_end = p.find("<|im_end|>", user_start)
                        if user_end >= 0:
                            question = p[user_start:user_end].strip()

                            # Strip "Options:" and everything after it if present
                            # This ensures the reward model only sees the question text, not the multiple choice options
                            if "Options:" in question:
                                question = question.split("Options:")[0].strip()

                            questions.append(question)
                        else:
                            logger.warning("Could not find user message end in prompt")
                            questions.append("Unknown Question")
                    else:
                        logger.warning("Could not find user message in prompt")
                        questions.append("Unknown Question")
                except Exception as e:
                    logger.warning(f"Error extracting question from string prompt: {e}")
                    questions.append("Unknown Question")
            elif isinstance(p, list):
                # Message list format (old format, kept for compatibility)
                for msg in reversed(p):
                    if msg['role'] == 'user':
                        question = msg['content']
                        # Strip "Options:" and everything after it if present
                        if "Options:" in question:
                            question = question.split("Options:")[0].strip()
                        questions.append(question)
                        break
                else:
                    questions.append("Unknown Question")
            else:
                logger.warning(f"Unexpected prompt type: {type(p)}")
                questions.append("Unknown Question")

        # Extract generated text from completions
        candidates = []
        for c in completions:
            if isinstance(c, list) and len(c) > 0:
                candidates.append(c[0]['content'])
            else:
                candidates.append(str(c))

        # Run async evaluation and get detailed results
        detailed_results = self._run_async_batch(questions, references, candidates)

        # Store detailed info for visualization
        self.last_batch_details = []
        for i, (q, r, c, detail) in enumerate(zip(questions, references, candidates, detailed_results)):
            self.last_batch_details.append({
                "question": q,
                "reference": r,
                "candidate": c,
                "score": detail["score"],
                "scores": detail["scores"],  # Store individual scores
                "logprobs": detail.get("logprobs"),  # Store logprobs
                "decision": detail["decision"],
                "response_text": detail["response_text"]
            })

        # Return just the scores for GRPO
        return [detail["score"] for detail in detailed_results]

    def _run_async_batch(self, questions, references, candidates):
        """Helper to run async batch synchronously. Returns detailed results."""

        async def batch_runner():
            # Instantiate model inside the loop to ensure client is attached to current loop
            # Create client and semaphore inside the loop
            client = genai.Client(api_key=self.api_key)
            sem = asyncio.Semaphore(30)

            try:
                tasks = []

                # For each candidate, we need to evaluate multiple criteria
                criteria = ['accuracy', 'completeness', 'clarity']

                for q, r, c in zip(questions, references, candidates):
                    # Create tasks for all criteria for this candidate
                    candidate_tasks = []
                    for crit in criteria:
                        candidate_tasks.append(self._get_score_async(client, sem, q, r, c, crit))
                    tasks.append(asyncio.gather(*candidate_tasks))

                # Wait for all evaluations
                results_per_candidate = await asyncio.gather(*tasks)

                # Process results
                final_results = []
                for i, candidate_results in enumerate(results_per_candidate):
                    # candidate_results is a list of dicts (one per criterion)
                    scores = {}
                    total_score = 0.0

                    # 1. Accuracy
                    acc_result = candidate_results[0]
                    scores['accuracy'] = acc_result['score']

                    total_score += self.config.accuracy_weight * acc_result['score']

                    # 2. Completeness
                    comp_result = candidate_results[1]
                    scores['completeness'] = comp_result['score']
                    total_score += self.config.completeness_weight * comp_result['score']

                    # 3. Clarity
                    clar_result = candidate_results[2]
                    scores['clarity'] = clar_result['score']
                    total_score += self.config.clarity_weight * clar_result['score']

                    # 4. Length Penalty
                    len_penalty = self._compute_length_penalty(candidates[i])
                    scores['length_penalty'] = len_penalty
                    total_score += self.config.length_penalty_weight * len_penalty

                    final_results.append({
                        "score": total_score,
                        "scores": scores,
                        "logprob_yes": acc_result['logprob_yes'],  # Just keep accuracy logprobs for debug
                        "logprob_no": acc_result['logprob_no'],
                        "logprobs": {
                            "accuracy": (acc_result['logprob_yes'], acc_result['logprob_no']),
                            "completeness": (comp_result['logprob_yes'], comp_result['logprob_no']),
                            "clarity": (clar_result['logprob_yes'], clar_result['logprob_no'])
                        },
                        "decision": f"Acc:{acc_result['decision']}, Comp:{comp_result['decision']}, Clar:{clar_result['decision']}",
                        "response_text": "Multi-criteria evaluation"
                    })

                return final_results
            finally:
                # Explicitly close the client to prevent "Event loop is closed" errors
                # This ensures underlying http sessions/transports are closed before the loop ends
                try:
                    # Check for various close methods depending on SDK version/structure
                    if hasattr(client, "close"):
                        client.close()
                    elif hasattr(client, "aio") and hasattr(client.aio, "close"):
                        # If aio is the async client
                        if asyncio.iscoroutinefunction(client.aio.close):
                            await client.aio.close()
                        else:
                            client.aio.close()
                except Exception as e:
                    logger.warning(f"Error closing Gemini client: {e}")

        try:
            return list(asyncio.run(batch_runner()))
        except Exception as e:
            logger.error(f"Error in async batch execution: {e}")
            # Return error dicts instead of just 0.0
            return [{
                "score": 0.0,
                "scores": {},
                "logprob_yes": None,
                "logprob_no": None,
                "decision": "Error",
                "response_text": str(e)
            }] * len(questions)
