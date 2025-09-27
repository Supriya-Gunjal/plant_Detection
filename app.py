import os
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from helpers.gemini_client import detect_plant_disease

load_dotenv()  # Load API key and other env vars

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def create_app():
    app = Flask(__name__)
    app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.secret_key = os.getenv("SECRET_KEY", "dev-secret")

    @app.route("/", methods=["GET", "POST"])
    def index():
        if request.method == "POST":
            language = request.form.get("language", "English")

            if "image_file" not in request.files:
                flash(("error", "No image uploaded."))
                return redirect(url_for("index"))

            file = request.files["image_file"]
            if file.filename == "":
                flash(("error", "No selected file."))
                return redirect(url_for("index"))

            if not allowed_file(file.filename):
                flash(("error", "Invalid file type. Upload PNG/JPG/WebP."))
                return redirect(url_for("index"))

            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)

            try:
                result = detect_plant_disease(save_path, language=language)
            except Exception as e:
                flash(("error", f"Plant detection failed: {e}"))
                return redirect(url_for("index"))

            return render_template("plant_result.html", result=result, language=language)

        return render_template("index.html")

    return app

if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)
