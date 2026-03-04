import json


def preprocess_data(input_file, paragraph_texts_file, output_file, testing=False):
    # Load your data
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Load paragraph texts (you'll need this mapping: paragraph_id -> text)
    with open(paragraph_texts_file, 'r', encoding='utf-8') as f:
        paragraphs = json.load(f)
    
    processed_data = []
    for item in data:
        processed_item = {
            "id": item["id"],
            "question": item["question"],
            "paragraph_0": paragraphs[item["paragraphs"][0]],
            "paragraph_1": paragraphs[item["paragraphs"][1]],
            "paragraph_2": paragraphs[item["paragraphs"][2]],
            "paragraph_3": paragraphs[item["paragraphs"][3]],
        }
        if testing:
            processed_item["relevant_index"] = -1  # Dummy value for testing
        else:
            processed_item["relevant_index"] = item["paragraphs"].index(item["relevant"])  # Find which index (0-3) corresponds to the relevant paragraph

        
        processed_data.append(processed_item)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=2)


preprocess_data("./Data/train.json", "./Data/context.json", "./Data/train_processed_ps.json", testing=False)
preprocess_data("./Data/valid.json", "./Data/context.json", "./Data/valid_processed_ps.json", testing=False)
preprocess_data("./Data/test.json", "./Data/context.json", "./Data/test_processed_ps.json", testing=True)


