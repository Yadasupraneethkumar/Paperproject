from transformers import pipeline


class SummarizerAgent:

    def __init__(self):

        self.summarizer = pipeline("document-question-answering", model="facebook/bart-large-cnn")

    def summarize(self, title, context):

        text = " ".join(context[:5])

        prompt = f"""Analyze the following research paper content and extract:
        
        Problem:
        Dataset:
        Method:
        Results:
        
        Content:
        {text[:1500]}
        """

        result = self.summarizer(
            prompt,
            max_length=200,
            min_length=50,
            do_sample=False
        )[0]["generated_text"]

        return {
            "title": title,
            "summary": result
        }