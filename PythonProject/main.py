from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

app = Flask(__name__)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

#generator = pipeline("text-generation", model="sberbank-ai/rugpt3medium_based_on_gpt2")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")

def extract_film_title(generated_text: str) -> str:

    if not generated_text:
        return ""

    m = re.search(r'«([^»]{2,100})»', generated_text)
    if m:
        return m.group(1).strip()

    return generated_text.strip().splitlines()[0][:80].strip()


def generate_recommendation(mood, genre=""):
    if genre:
        user_prompt = f"Назови ОДИН фильм в жанре «{genre}» для {mood} настроения. Ответь строго: «НАЗВАНИЕ»"
    else:
        user_prompt = f"Назови ОДИН фильм для {mood} настроения. Ответь строго: «НАЗВАНИЕ»"

    messages = [
        {"role": "system", "content": "Ты — кинокритик. Отвечай только названием фильма в кавычках, без лишних слов."},
        {"role": "user", "content": user_prompt}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=30,
        do_sample=False,
        temperature=0.1,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Извлекаем ответ после "assistant"
    if "assistant" in text:
        response = text.split("assistant")[-1].strip()
        return response

    return text[len(prompt):].strip()

@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""
    confidence = None
    confidence_warning = ""

    if request.method == "POST":
        user_text = request.form["message"]
        genre = request.form.get("genre", "")

        result = sentiment_analyzer(user_text)[0]
        label = result["label"]
        score = result["score"]
        confidence = f"{score * 100:.1f}%"

        if score < 0.6:
            confidence_warning = "Не уверен в ответе, попробуйте перефразировать."
            mood = "нейтральное"
        elif score >= 0.9:
            if label == "POSITIVE":
                mood = "очень хорошее"
            elif label == "NEGATIVE":
                mood = "очень плохое"
            else:
                mood = "нейтральное"
        else:
            if label == "POSITIVE":
                mood = "хорошее"
            elif label == "NEGATIVE":
                mood = "плохое"
            else:
                mood = "нейтральное"

        ai_text = extract_film_title(generate_recommendation(mood, genre))
        recommendation = f"Уверенность модели: {confidence}<br>Настроение: {mood}.<br>Рекомендация: {ai_text}"
        if confidence_warning:
            recommendation += f"<br>{confidence_warning}"

    return render_template("index.html", recommendation=recommendation, user_text=user_text)


if __name__ == "__main__":
    app.run(debug=True)