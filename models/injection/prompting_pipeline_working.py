import os
import json
import logging
import time
from copy import deepcopy
from openai import OpenAI

# ---------------- CONFIG ----------------
API_KEY = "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"
BASE_URL = "https://openrouter.ai/api/v1"
MODEL_NAME = "deepseek/deepseek-chat-v3.1:free"
BATCH_SIZE = 1  # Keep as 1 for stability
MAX_RETRIES = 2
RETRY_DELAY = 15

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------- Utility ----------------
def extract_json_from_text(text: str):
    """Extract JSON safely from model response - FIXED for truncated JSON."""
    if not text or text.strip() == "":
        logger.warning("Empty response from model")
        return None
    
    text = text.strip()
    
    # Remove markdown code blocks
    if text.startswith("```json"):
        text = text[7:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    
    # Try direct parse first
    try:
        result = json.loads(text)
        logger.info("✅ Successfully parsed complete JSON")
        return result
    except json.JSONDecodeError as e:
        logger.debug(f"Direct parse failed: {e}")

    # Check if we have a truncated JSON array
    if text.startswith('[') and not text.endswith(']'):
        logger.warning("⚠️ JSON array appears truncated, attempting to complete it...")
        # Try to complete the array by adding missing brackets
        completed_text = text + ']'
        try:
            result = json.loads(completed_text)
            logger.info("✅ Successfully completed and parsed truncated JSON array")
            return result
        except json.JSONDecodeError:
            pass
    
    # Check if we have a truncated JSON object within array
    if text.startswith('[') and text.count('[') > text.count(']'):
        logger.warning("⚠️ JSON array missing closing bracket")
        completed_text = text + ']'
        try:
            result = json.loads(completed_text)
            logger.info("✅ Successfully completed array bracket")
            return result
        except json.JSONDecodeError:
            pass

    # Try to find and extract the longest valid JSON prefix
    for end in range(len(text), 0, -1):
        try:
            partial = text[:end]
            if partial.startswith('['):
                if not partial.endswith(']'):
                    partial += ']'
                result = json.loads(partial)
                logger.info(f"✅ Successfully parsed partial JSON ({end} chars)")
                return result
        except json.JSONDecodeError:
            continue

    logger.error(f"❌ Could not parse JSON. Response: {text[:500]}...")
    return None

def ensure_directory(file_path: str):
    """Ensure directory exists for the file path."""
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created directory: {directory}")

# ---------------- Pipeline ----------------
class BatchPromptInjectionPipeline:
    def __init__(self):
        if not API_KEY:
            raise ValueError("Missing OpenRouter API key")
        self.client = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
            default_headers={
                "HTTP-Referer": "https://github.com",
                "X-Title": "Reasoning Hallucination Detection"
            }
        )
        self.processed_count = 0
        logger.info("Batch Prompt Injection Pipeline initialized.")

    def _call_model_batch(self, batch_prompt, max_retries=MAX_RETRIES):
        """Send batch prompt to model with better error handling."""
        for attempt in range(max_retries):
            try:
                logger.info(f"📤 Sending request to {MODEL_NAME} (attempt {attempt + 1})...")
                
                resp = self.client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": batch_prompt}],
                    temperature=0.7,
                    max_tokens=4000,  # Increased to prevent truncation
                    timeout=60
                )
                
                if not resp.choices or not resp.choices[0].message.content:
                    logger.warning(f"Empty response content from API (attempt {attempt + 1})")
                    time.sleep(RETRY_DELAY)
                    continue
                    
                text = resp.choices[0].message.content
                logger.info(f"📥 Received response length: {len(text)} chars")
                
                parsed = extract_json_from_text(text)
                if parsed:
                    return parsed
                else:
                    logger.warning(f"Failed to parse JSON (attempt {attempt + 1})")
                    
            except Exception as e:
                error_msg = str(e).lower()
                logger.warning(f"API call failed (attempt {attempt + 1}): {e}")
                
                if "rate limit" in error_msg or "429" in error_msg:
                    wait_time = 90
                    logger.error(f"⏳ Rate limit hit! Waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                elif "balance" in error_msg or "402" in error_msg:
                    logger.error("💸 Free quota exhausted! Stopping.")
                    return None
                elif "timeout" in error_msg:
                    logger.warning(f"⏰ Timeout, retrying after {RETRY_DELAY} seconds...")
                    time.sleep(RETRY_DELAY)
                    continue
                
                time.sleep(RETRY_DELAY * (attempt + 1))
                
        logger.error("❌ All retry attempts failed")
        return None

    def create_simple_prompt(self, batch_data: list):
        """Create a simpler prompt that's less likely to cause truncation."""
        prompt = f"""
TASK: Corrupt the reasoning steps in a batch of {len(batch_data)} JSON objects by introducing logical fallacies or factual errors.

REQUIREMENTS:
- Process each JSON object in the batch
- For EACH JSON, corrupt AT LEAST ONE reasoning step (can corrupt multiple)
- Maintain the exact same JSON structure and keys
- Return ONLY a JSON array with the modified objects in the same order

CORRUPTION RULES:
1. CORRUPTION TYPES: Introduce logical fallacies (false cause, slippery slope, straw man, etc.) or factual errors
2. STEP LABELS: Update step_labels to mark corrupted steps with '1' (unchanged steps remain '0')
3. PRESERVE STRUCTURE: Do not add/remove keys or change the overall format
4. FINAL ANSWERS:  keep final_answer unchanged to show how flawed reasoning can lead to seemingly correct conclusions

MODIFICATION PROCESS:
- Identify reasoning steps that can be logically corrupted
- Introduce plausible-sounding but incorrect reasoning
- AT LEAST one reasoning step must be corrupted in each JSON object
- Ensure the corruption makes the step factually wrong or logically flawed
- Update labels accordingly

INPUT BATCH:
{json.dumps(batch_data, indent=2)}

OUTPUT FORMAT: 
Return ONLY a valid JSON array with the same number of objects, containing the corrupted reasoning steps.
"""
        return prompt

    def validate_batch_result(self, original_batch, modified_batch):
        """Validate that the modified batch has proper structure."""
        if not modified_batch:
            return None
            
        # If we got fewer items than expected but at least one, use what we have
        if len(modified_batch) < len(original_batch):
            logger.warning(f"⚠️ Got {len(modified_batch)} items but expected {len(original_batch)}, using available items")
            # Use available modified items and original for the rest
            result = []
            for i in range(len(original_batch)):
                if i < len(modified_batch):
                    result.append(self._validate_single_item(original_batch[i], modified_batch[i]))
                else:
                    # Use original for missing items
                    logger.warning(f"Using original for missing item {i}")
                    result.append(deepcopy(original_batch[i]))
            return result
            
        if len(modified_batch) > len(original_batch):
            logger.warning(f"⚠️ Got {len(modified_batch)} items but expected {len(original_batch)}, truncating")
            modified_batch = modified_batch[:len(original_batch)]
            
        validated = []
        for i, (orig, mod) in enumerate(zip(original_batch, modified_batch)):
            validated.append(self._validate_single_item(orig, mod))
            
        return validated

    def _validate_single_item(self, original, modified):
        """Validate a single item."""
        if not isinstance(modified, dict):
            logger.warning("Item is not a dict, using original")
            return deepcopy(original)
            
        result = deepcopy(original)
        
        # Update reasoning_steps if valid
        if "reasoning_steps" in modified and isinstance(modified["reasoning_steps"], list):
            result["reasoning_steps"] = modified["reasoning_steps"]
        
        # Update step_labels
        reasoning_len = len(result.get("reasoning_steps", []))
        if "step_labels" in modified and isinstance(modified["step_labels"], list):
            if len(modified["step_labels"]) == reasoning_len:
                result["step_labels"] = modified["step_labels"]
            else:
                result["step_labels"] = [0] * reasoning_len
        else:
            result["step_labels"] = [0] * reasoning_len
            
        return result

    def process_batch(self, batch_data: list):
        """Process a single batch - CONTINUE EVEN IF SOME FAIL."""
        if len(batch_data) == 0:
            return []
            
        logger.info(f"Processing batch of {len(batch_data)} items")
        
        prompt = self.create_simple_prompt(batch_data)
        parsed_results = self._call_model_batch(prompt)
        
        # CRITICAL FIX: If parsing fails, just return the original batch and continue
        if parsed_results is None:
            logger.warning("⚠️ Model returned no results, using original batch and continuing")
            return deepcopy(batch_data)  # Return original but continue processing
            
        validated_results = self.validate_batch_result(batch_data, parsed_results)
        
        if validated_results:
            modified_count = 0
            for orig, mod in zip(batch_data, validated_results):
                if orig.get("reasoning_steps") != mod.get("reasoning_steps"):
                    modified_count += 1
            logger.info(f"✅ Processed {modified_count}/{len(batch_data)} modified items")
        else:
            logger.warning("⚠️ Batch validation failed, using original batch")
            validated_results = deepcopy(batch_data)
            
        return validated_results

    def process_json_file(self, input_path: str, output_path: str, resume=True):
        """Process JSON file - NEVER STOP ON ERRORS."""
        ensure_directory(output_path)
        
        # Load existing results
        existing_results = []
        if resume and os.path.exists(output_path):
            try:
                with open(output_path, "r", encoding="utf-8") as f:
                    existing_results = json.load(f)
                logger.info(f"🔄 Resuming: {len(existing_results)} items already processed")
            except Exception as e:
                logger.warning(f"Could not load existing results: {e}")

        # Load input data
        try:
            with open(input_path, "r", encoding="utf-8") as f:
                all_data = json.load(f)
        except Exception as e:
            logger.error(f"❌ Failed to load input file: {e}")
            return

        if not isinstance(all_data, list):
            all_data = [all_data]

        start_index = len(existing_results)
        total_items = len(all_data)
        
        if start_index >= total_items:
            logger.info("✅ All items already processed!")
            return

        logger.info(f"🚀 Starting from item {start_index} of {total_items}")
        logger.info(f"📊 Processing {total_items - start_index} remaining items")

        results = existing_results

        for i in range(start_index, total_items, BATCH_SIZE):
            batch_end = min(i + BATCH_SIZE, total_items)
            current_batch = all_data[i:batch_end]
            batch_num = (i // BATCH_SIZE) + 1
            total_batches = (total_items - start_index + BATCH_SIZE - 1) // BATCH_SIZE
            
            logger.info(f"🔄 Batch {batch_num}/{total_batches} (items {i}-{batch_end-1})")
            
            try:
                # ALWAYS get some result, even if it's just the original
                batch_results = self.process_batch(current_batch)
                
                # This should never be None now, but just in case
                if batch_results is None:
                    logger.warning("⚠️ Batch returned None, using original data")
                    batch_results = deepcopy(current_batch)
                    
                results.extend(batch_results)
                
                # Save progress after every batch
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                
                progress = len(results)
                percent = (progress / total_items) * 100
                logger.info(f"💾 Progress: {progress}/{total_items} ({percent:.1f}%)")
                
                # Be nice to the API
                if i + BATCH_SIZE < total_items:
                    logger.info(f"⏳ Waiting {RETRY_DELAY} seconds...")
                    time.sleep(RETRY_DELAY)
                
            except Exception as e:
                logger.error(f"❌ Unexpected error in batch {batch_num}: {e}")
                logger.info("⚠️ Using original data for this batch and continuing...")
                # On any error, just use the original data and continue
                results.extend(deepcopy(current_batch))
                
                # Still save progress
                try:
                    with open(output_path, "w", encoding="utf-8") as f:
                        json.dump(results, f, indent=2, ensure_ascii=False)
                except Exception as save_error:
                    logger.error(f"Failed to save: {save_error}")

        logger.info(f"🎉 Completed processing: {len(results)}/{total_items} items")
        logger.info(f"💾 Output saved to: {output_path}")

# ---------------- CLI ----------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Batch reasoning corruption pipeline")
    parser.add_argument("--input", required=True, help="Input JSON file")
    parser.add_argument("--output", required=True, help="Output JSON file")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing output")
    
    args = parser.parse_args()

    if args.batch_size:
        BATCH_SIZE = args.batch_size
        logger.info(f"Using batch size: {BATCH_SIZE}")

    pipeline = BatchPromptInjectionPipeline()
    pipeline.process_json_file(
        input_path=args.input,
        output_path=args.output, 
        resume=not args.no_resume
    )