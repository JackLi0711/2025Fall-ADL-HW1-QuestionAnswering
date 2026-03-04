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
            "context": paragraphs[item["relevant"]],
        }
        # print(processed_item["context"], "\n")
        if not testing:
            # processed_item["context"] = paragraphs[item["relevant"]],  # Use the relevant paragraph as context
            processed_item["answers"] = {
                "text": [item["answer"]["text"]],
                "answer_start": [item["answer"]["start"]]
            }
        
        processed_data.append(processed_item)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=2)


preprocess_data("./Data/train.json", "./Data/context.json", "./Data/train_processed_ss.json", testing=False)
preprocess_data("./Data/valid.json", "./Data/context.json", "./Data/valid_processed_ss.json", testing=False)
