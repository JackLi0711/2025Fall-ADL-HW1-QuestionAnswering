# Arguments: $1 = path to context.json, $2 = path to test.json, $3 = path to prediction.csv
CONTEXT_PATH="$1"
TEST_PATH="$2"
OUTPUT_PATH="$3"

# Intermediate output from paragraph_selection__inference.py
INTERMEDIATE_JSON="./paragraph_selection/test_inference.json"

# Run paragraph selection inference
python paragraph_selection__inference.py --context_path "$CONTEXT_PATH" --test_path "$TEST_PATH" --output_path "$INTERMEDIATE_JSON"

# Run span selection inference
python span_selection__inference.py --context_path "$CONTEXT_PATH" --test_path "$INTERMEDIATE_JSON" --output_path "$OUTPUT_PATH"
