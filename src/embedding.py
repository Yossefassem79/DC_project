from transformers import AutoTokenizer, AutoModel
import torch


# 🔹 load pretrained model (lightweight BERT)
MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

# set evaluation mode (important)
model.eval()


def get_bert_embeddings(text_list, batch_size=32):
    """
    Generate BERT embeddings using DistilBERT.

    Args:
        text_list (list): list of input texts
        batch_size (int): batch size for processing

    Returns:
        numpy array of embeddings (n_samples, 768)
    """

    all_embeddings = []

    # process in batches (important for performance)
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)

        # CLS token embedding
        embeddings = outputs.last_hidden_state.mean(dim=1)

        # move to CPU + convert to numpy
        all_embeddings.append(embeddings.cpu().numpy())

    # concatenate all batches
    import numpy as np
    return np.vstack(all_embeddings)