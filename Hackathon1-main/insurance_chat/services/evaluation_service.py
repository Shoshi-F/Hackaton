import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "gpt-5.4"


class EvaluationService:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("חסר OPENAI_API_KEY במשתני הסביבה")

        self.client = OpenAI(api_key=api_key)

    def evaluate_conversation(self, conversation_history: list[dict]) -> dict:
        evaluation_prompt = """
אתה בוחן שיחת סימולציה של נציג שירות.

נתח את ביצועי הנציג לפי הקריטריונים:
- אדיבות
- הקשבה
- בירור צרכים
- בהירות ההסבר
- סיכום וסגירת שיחה

החזר JSON בלבד במבנה הבא:
{
  "scores": {
    "courtesy": 0,
    "listening": 0,
    "needs_analysis": 0,
    "clarity": 0,
    "closure": 0
  },
  "overall_score": 0,
  "strengths": [],
  "improvements": [],
  "summary": ""
}
""".strip()

        formatted_history = []
        for msg in conversation_history:
            role = "נציג" if msg["role"] == "user" else "לקוח"
            formatted_history.append(f"{role}: {msg['content']}")

        full_text = "\n".join(formatted_history)

        response = self.client.responses.create(
            model=MODEL,
            instructions=evaluation_prompt,
            input=full_text,
        )

        raw_response = response.output_text.strip()

        try:
            return json.loads(raw_response)
        except json.JSONDecodeError:
            return {
                "scores": {},
                "overall_score": 0,
                "strengths": [],
                "improvements": [],
                "summary": raw_response,
            }