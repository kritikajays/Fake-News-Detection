import pickle
from flask import Flask, render_template_string, request

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

PAGE = """<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fake News Detection</title>
<body style="font-family:Verdana;max-width:640px;margin:auto;padding:20px">
<h1>Fake News Detection</h1>
<form method="post">
  <textarea name="news" rows="10" style="width:100%" required
   placeholder="Paste an English news article">{{ news }}</textarea>
  <button>Check news</button>
</form>
{% if result %}<h2>{{ result }}</h2>{% endif %}
<p>This is a model's guess from writing patterns, not a fact check.</p>"""


@app.route("/", methods=["GET", "POST"])
def home():
    news, result = "", None
    if request.method == "POST":
        news = request.form.get("news", "")
        vec = vectorizer.transform([news])
        if len(news.split()) < 30 or vec.nnz == 0:
            result = "Please paste at least 30 words of English news."
        else:
            probs = model.predict_proba(vec)[0]
            i = probs.argmax()
            result = f"Looks {model.classes_[i]} (model score {probs[i]:.0%})"
    return render_template_string(PAGE, news=news, result=result)


if __name__ == "__main__":
    app.run(debug=True)
