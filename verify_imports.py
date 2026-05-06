try:
    from sentence_transformers import SentenceTransformer
    from transformers import PreTrainedModel
    print("IMPORTS SUCCESSFUL")
except Exception as e:
    print("IMPORT ERROR:", e)
