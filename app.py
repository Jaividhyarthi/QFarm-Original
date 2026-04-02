"""
Q-Farm: AI + Quantum Smart Crop Advisory System
Flask application with Firebase auth, ML crop prediction, and quantum optimization.
"""
import os
import json
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from config import SECRET_KEY
from auth import (
    signup_user, login_user, login_required,
    set_session, clear_session, reset_password
)
from ai_model import recommender, FEATURE_NAMES
from quantum_opt import optimizer

app = Flask(__name__)
app.secret_key = SECRET_KEY

# ─── Initialize AI Model on startup ───
def init_model():
    if not recommender.load():
        print("Training model from dataset...")
        meta = recommender.train("dataset.csv")
        print(f"Model trained: accuracy={meta['accuracy']}, classes={meta['n_classes']}")
    else:
        print(f"Model loaded: accuracy={recommender.accuracy}")

init_model()


# ─── AUTH ROUTES ───

@app.route("/")
def index():
    if "user" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Please enter both email and password.", "error")
            return render_template("login.html")

        result = login_user(email, password)
        if result["success"]:
            set_session(result)
            flash(f"Welcome back!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash(result["error"], "error")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not all([name, email, password, confirm]):
            flash("All fields are required.", "error")
            return render_template("register.html")

        if password != confirm:
            flash("Passwords do not match.", "error")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template("register.html")

        result = signup_user(email, password, name)
        if result["success"]:
            set_session(result)
            flash("Account created successfully!", "success")
            return redirect(url_for("dashboard"))
        else:
            friendly = {
                "EMAIL_EXISTS": "An account with this email already exists.",
                "WEAK_PASSWORD : Password should be at least 6 characters": "Password must be at least 6 characters.",
            }
            flash(friendly.get(result["error"], result["error"]), "error")

    return render_template("register.html")


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        if email:
            result = reset_password(email)
            if result["success"]:
                flash("Password reset email sent. Check your inbox.", "success")
            else:
                flash("Could not send reset email. Check the address.", "error")
        else:
            flash("Please enter your email address.", "error")
    return render_template("forgot_password.html")


@app.route("/logout")
def logout():
    clear_session()
    flash("Logged out successfully.", "info")
    return redirect(url_for("login"))


# ─── MAIN APP ROUTES ───

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", user=session["user"])


@app.route("/field-analysis", methods=["GET", "POST"])
@login_required
def field_analysis():
    result = None
    soil_health = None
    params = {
        "N": 50, "P": 50, "K": 50,
        "temperature": 25, "humidity": 60, "ph": 6.5, "rainfall": 100
    }

    if request.method == "POST":
        try:
            params = {
                "N": float(request.form.get("N", 50)),
                "P": float(request.form.get("P", 50)),
                "K": float(request.form.get("K", 50)),
                "temperature": float(request.form.get("temperature", 25)),
                "humidity": float(request.form.get("humidity", 60)),
                "ph": float(request.form.get("ph", 6.5)),
                "rainfall": float(request.form.get("rainfall", 100)),
            }
            result = recommender.predict(**params)
            soil_health = recommender.get_soil_health_score(
                params["N"], params["P"], params["K"], params["ph"]
            )
        except Exception as e:
            flash(f"Error: {str(e)}", "error")

    return render_template("field_analysis.html",
                           user=session["user"],
                           result=result,
                           soil_health=soil_health,
                           params=params,
                           feature_importances=recommender.feature_importances,
                           model_accuracy=recommender.accuracy)


@app.route("/advisory")
@login_required
def advisory():
    return render_template("advisory.html", user=session["user"])


@app.route("/api/advisory", methods=["POST"])
@login_required
def api_advisory():
    """Generate advisory based on crop and conditions."""
    try:
        data = request.json
        crop = data.get("crop", "Rice")
        advisories = recommender.generate_advisory(
            crop,
            float(data.get("N", 50)),
            float(data.get("P", 50)),
            float(data.get("K", 50)),
            float(data.get("temperature", 25)),
            float(data.get("humidity", 60)),
            float(data.get("ph", 6.5)),
            float(data.get("rainfall", 100)),
        )
        return jsonify({"success": True, "advisories": advisories})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/quantum", methods=["GET", "POST"])
@login_required
def quantum():
    irrigation_result = None
    fertilizer_result = None

    if request.method == "POST":
        action = request.form.get("action")

        if action == "irrigation":
            try:
                irrigation_result = optimizer.optimize_irrigation(
                    temperature=float(request.form.get("temperature", 30)),
                    humidity=float(request.form.get("humidity", 60)),
                    rainfall=float(request.form.get("rainfall", 50)),
                    soil_moisture=float(request.form.get("soil_moisture", 50)),
                    water_budget=int(request.form.get("water_budget", 3)),
                )
            except Exception as e:
                flash(f"Optimization error: {str(e)}", "error")

        elif action == "fertilizer":
            try:
                fertilizer_result = optimizer.optimize_fertilizer_mix(
                    target_N=float(request.form.get("target_N", 50)),
                    target_P=float(request.form.get("target_P", 30)),
                    target_K=float(request.form.get("target_K", 40)),
                    budget_per_acre=float(request.form.get("budget", 2000)),
                )
            except Exception as e:
                flash(f"Optimization error: {str(e)}", "error")

    return render_template("quantum.html",
                           user=session["user"],
                           irrigation_result=irrigation_result,
                           fertilizer_result=fertilizer_result,
                           method=optimizer.method)


@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    """API endpoint for crop prediction."""
    try:
        data = request.json
        result = recommender.predict(
            N=float(data.get("N", 50)),
            P=float(data.get("P", 50)),
            K=float(data.get("K", 50)),
            temperature=float(data.get("temperature", 25)),
            humidity=float(data.get("humidity", 60)),
            ph=float(data.get("ph", 6.5)),
            rainfall=float(data.get("rainfall", 100)),
        )
        soil = recommender.get_soil_health_score(
            float(data.get("N", 50)), float(data.get("P", 50)),
            float(data.get("K", 50)), float(data.get("ph", 6.5))
        )
        return jsonify({"success": True, "recommendations": result, "soil_health": soil})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


# ─── ERROR HANDLERS ───

@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("500.html"), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG", "0") == "1")
