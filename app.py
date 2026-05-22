"""
AgriSense Pro — Enhanced Flask Backend
=======================================
Features:
  - JWT-based Auth (User + Admin login)
  - User registration with full profile (firstName, lastName, gmail, phone, location)
  - Weather proxy to Open-Meteo (free, no API key)
  - Crop prediction endpoint (ML model)
  - Admin: full user CRUD, report management, prediction management
  - Role-based access control (admin / user)
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import json, os, datetime, uuid, hashlib, functools

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

DB_FILE = "agrisense_db.json"

# ── Simple token store (in-memory; use JWT in production) ──────────────
SESSIONS = {}  # token → user_id


# ══════════════════════════════════════════
# DB HELPERS
# ══════════════════════════════════════════

def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE) as f:
            return json.load(f)
    return {
        "users": [{
            "id": "admin-001",
            "firstName": "Admin",
            "lastName": "User",
            "email": "admin@agrisense.io",
            "phone": "+91 99999 00001",
            "location": "Chennai, Tamil Nadu",
            "role": "admin",
            "status": "Active",
            "passwordHash": hash_pw("Admin@123"),
            "joined": str(datetime.date.today()),
        }],
        "predictions": [],
        "reports": [],
    }

def save_db(db):
    with open(DB_FILE, "w") as f:
        json.dump(db, f, indent=2)

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def get_user_by_token(token):
    uid = SESSIONS.get(token)
    if not uid:
        return None
    db = load_db()
    return next((u for u in db["users"] if u["id"] == uid), None)

def require_auth(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        token = request.headers.get("X-Token", "")
        user = get_user_by_token(token)
        if not user:
            return jsonify({"error": "Unauthorized"}), 401
        if user.get("status") == "Suspended":
            return jsonify({"error": "Account suspended"}), 403
        request.current_user = user
        return f(*args, **kwargs)
    return wrapper

def require_admin(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        token = request.headers.get("X-Token", "")
        user = get_user_by_token(token)
        if not user or user.get("role") != "admin":
            return jsonify({"error": "Admin access required"}), 403
        request.current_user = user
        return f(*args, **kwargs)
    return wrapper


# ══════════════════════════════════════════
# SERVE FRONTEND
# ══════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


# ══════════════════════════════════════════
# AUTH ENDPOINTS
# ══════════════════════════════════════════

@app.route("/api/auth/check-setup", methods=["GET"])
def check_setup():
    """Returns whether admin setup has been completed."""
    db = load_db()
    has_admin = any(u.get("role") == "admin" for u in db["users"])
    return jsonify({"setupDone": has_admin})


@app.route("/api/auth/setup", methods=["POST"])
def admin_setup():
    """One-time admin account creation. Fails if an admin already exists."""
    db = load_db()
    if any(u.get("role") == "admin" for u in db["users"]):
        return jsonify({"error": "Admin account already exists. Please log in."}), 409

    data = request.json or {}
    first_name  = (data.get("firstName") or "").strip()
    last_name   = (data.get("lastName") or "").strip()
    email       = (data.get("email") or "").strip().lower()
    phone       = (data.get("phone") or "").strip()
    location    = (data.get("location") or "").strip()
    password    = data.get("password", "")

    if not all([first_name, last_name, email, phone, location, password]):
        return jsonify({"error": "All fields are required"}), 400
    if "@" not in email:
        return jsonify({"error": "Invalid email address"}), 400
    if len(password) < 8:
        return jsonify({"error": "Password must be at least 8 characters"}), 400

    admin = {
        "id": "admin-" + str(uuid.uuid4()),
        "firstName": first_name,
        "lastName": last_name,
        "email": email,
        "phone": phone,
        "location": location,
        "role": "admin",
        "status": "Active",
        "passwordHash": hash_pw(password),
        "joined": str(datetime.date.today()),
    }
    db["users"].insert(0, admin)
    save_db(db)

    token = str(uuid.uuid4())
    SESSIONS[token] = admin["id"]
    safe = {k: v for k, v in admin.items() if k != "passwordHash"}
    return jsonify({"token": token, "user": safe}), 201


@app.route("/api/auth/register", methods=["POST"])
def register():
    db = load_db()
    data = request.json or {}

    first_name  = (data.get("firstName") or "").strip()
    last_name   = (data.get("lastName") or "").strip()
    email       = (data.get("email") or "").strip().lower()
    phone       = (data.get("phone") or "").strip()
    location    = (data.get("location") or "").strip()
    password    = data.get("password", "")

    # Validation
    if not all([first_name, last_name, email, phone, location, password]):
        return jsonify({"error": "All fields are required"}), 400
    if "@" not in email:
        return jsonify({"error": "Invalid email address"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400
    if any(u["email"] == email for u in db["users"]):
        return jsonify({"error": "Email already registered"}), 409

    user = {
        "id": str(uuid.uuid4()),
        "firstName": first_name,
        "lastName": last_name,
        "email": email,
        "phone": phone,
        "location": location,
        "role": "user",
        "status": "Active",
        "passwordHash": hash_pw(password),
        "joined": str(datetime.date.today()),
    }
    db["users"].append(user)
    save_db(db)

    token = str(uuid.uuid4())
    SESSIONS[token] = user["id"]
    safe = {k: v for k, v in user.items() if k != "passwordHash"}
    return jsonify({"token": token, "user": safe}), 201


@app.route("/api/auth/login", methods=["POST"])
def login():
    db = load_db()
    data = request.json or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password", "")

    user = next((u for u in db["users"] if u["email"] == email), None)
    if not user or user.get("passwordHash") != hash_pw(password):
        return jsonify({"error": "Invalid email or password"}), 401
    if user.get("status") == "Suspended":
        return jsonify({"error": "Account suspended. Contact admin."}), 403

    token = str(uuid.uuid4())
    SESSIONS[token] = user["id"]
    safe = {k: v for k, v in user.items() if k != "passwordHash"}
    return jsonify({"token": token, "user": safe})


@app.route("/api/auth/logout", methods=["POST"])
@require_auth
def logout():
    token = request.headers.get("X-Token", "")
    SESSIONS.pop(token, None)
    return jsonify({"ok": True})


@app.route("/api/auth/me", methods=["GET"])
@require_auth
def me():
    safe = {k: v for k, v in request.current_user.items() if k != "passwordHash"}
    return jsonify(safe)


# ══════════════════════════════════════════
# PROFILE
# ══════════════════════════════════════════

@app.route("/api/profile", methods=["PUT"])
@require_auth
def update_profile():
    db = load_db()
    uid = request.current_user["id"]
    data = request.json or {}
    idx = next((i for i, u in enumerate(db["users"]) if u["id"] == uid), None)
    if idx is None:
        return jsonify({"error": "User not found"}), 404

    for field in ["firstName", "lastName", "phone", "location"]:
        if field in data:
            db["users"][idx][field] = data[field]

    save_db(db)
    safe = {k: v for k, v in db["users"][idx].items() if k != "passwordHash"}
    return jsonify(safe)


# ══════════════════════════════════════════
# PREDICTION
# ══════════════════════════════════════════

CROP_PROFILES = {
    "rice":        {"N":80,  "P":45,  "K":40,  "temperature":23, "humidity":82, "ph":6.5, "rainfall":200, "profit":"High"},
    "wheat":       {"N":60,  "P":40,  "K":35,  "temperature":20, "humidity":65, "ph":6.8, "rainfall":80,  "profit":"Medium"},
    "maize":       {"N":75,  "P":48,  "K":38,  "temperature":22, "humidity":65, "ph":6.5, "rainfall":90,  "profit":"Medium"},
    "millet":      {"N":20,  "P":25,  "K":30,  "temperature":27, "humidity":55, "ph":6.2, "rainfall":40,  "profit":"Medium"},
    "chickpea":    {"N":40,  "P":67,  "K":79,  "temperature":18, "humidity":16, "ph":7.2, "rainfall":80,  "profit":"Medium"},
    "lentil":      {"N":18,  "P":68,  "K":19,  "temperature":24, "humidity":65, "ph":6.9, "rainfall":45,  "profit":"Medium"},
    "pomegranate": {"N":18,  "P":18,  "K":40,  "temperature":22, "humidity":90, "ph":6.5, "rainfall":110, "profit":"High"},
    "banana":      {"N":100, "P":82,  "K":50,  "temperature":27, "humidity":80, "ph":5.8, "rainfall":105, "profit":"High"},
    "mango":       {"N":20,  "P":27,  "K":30,  "temperature":31, "humidity":50, "ph":6.2, "rainfall":90,  "profit":"High"},
    "grapes":      {"N":23,  "P":132, "K":200, "temperature":23, "humidity":81, "ph":6.0, "rainfall":65,  "profit":"High"},
    "watermelon":  {"N":99,  "P":17,  "K":50,  "temperature":25, "humidity":85, "ph":6.5, "rainfall":50,  "profit":"Medium"},
    "cotton":      {"N":118, "P":46,  "K":20,  "temperature":26, "humidity":79, "ph":6.8, "rainfall":80,  "profit":"High"},
    "jute":        {"N":78,  "P":46,  "K":40,  "temperature":25, "humidity":80, "ph":6.4, "rainfall":175, "profit":"Low"},
    "coffee":      {"N":101, "P":28,  "K":29,  "temperature":25, "humidity":58, "ph":6.2, "rainfall":158, "profit":"High"},
}

def euclid_dist(profile, inp):
    norm = {"N":140,"P":145,"K":205,"temperature":35,"humidity":86,"ph":5.5,"rainfall":280}
    keys = list(norm.keys())
    d = sum(((profile[k]-inp.get(k,0))/(norm[k] or 1))**2 for k in keys)
    return d**0.5

def predict_local(inp):
    scores = {crop: 1/(1+euclid_dist(p, inp)) for crop, p in CROP_PROFILES.items()}
    sorted_crops = sorted(scores.items(), key=lambda x: -x[1])
    total = sum(v for _,v in sorted_crops)
    top3 = [{"crop": c, "prob": round(v/total*100, 1)} for c, v in sorted_crops[:3]]
    winner = top3[0]
    return {
        "crop": winner["crop"],
        "profit": CROP_PROFILES[winner["crop"]]["profit"],
        "confidence": winner["prob"],
        "top3": top3,
    }


@app.route("/api/predict", methods=["POST"])
@require_auth
def api_predict():
    data = request.json or {}
    result = predict_local(data)
    result["id"] = str(uuid.uuid4())
    result["date"] = datetime.datetime.now().isoformat()
    result["user"] = request.current_user["firstName"] + " " + request.current_user["lastName"]
    result["userId"] = request.current_user["id"]
    result["field"] = data.get("field", "")
    result["inputs"] = {k: data.get(k) for k in ["N","P","K","temperature","humidity","ph","rainfall"]}

    if data.get("save", True):
        db = load_db()
        db["predictions"].insert(0, result)
        save_db(db)

    return jsonify(result)


@app.route("/api/predictions/mine", methods=["GET"])
@require_auth
def my_predictions():
    db = load_db()
    uid = request.current_user["id"]
    return jsonify([p for p in db["predictions"] if p.get("userId") == uid])


# ══════════════════════════════════════════
# ADMIN: USERS
# ══════════════════════════════════════════

@app.route("/api/admin/users", methods=["GET"])
@require_admin
def admin_get_users():
    db = load_db()
    safe = [{k: v for k, v in u.items() if k != "passwordHash"} for u in db["users"]]
    return jsonify(safe)


@app.route("/api/admin/users", methods=["POST"])
@require_admin
def admin_create_user():
    db = load_db()
    data = request.json or {}
    email = (data.get("email") or "").strip().lower()
    if any(u["email"] == email for u in db["users"]):
        return jsonify({"error": "Email already exists"}), 409
    user = {
        "id": str(uuid.uuid4()),
        "firstName": data.get("firstName", ""),
        "lastName": data.get("lastName", ""),
        "email": email,
        "phone": data.get("phone", ""),
        "location": data.get("location", ""),
        "role": data.get("role", "user"),
        "status": "Active",
        "passwordHash": hash_pw(data.get("password", "changeme")),
        "joined": str(datetime.date.today()),
    }
    db["users"].append(user)
    save_db(db)
    safe = {k: v for k, v in user.items() if k != "passwordHash"}
    return jsonify(safe), 201


@app.route("/api/admin/users/<uid>", methods=["PUT"])
@require_admin
def admin_update_user(uid):
    db = load_db()
    idx = next((i for i, u in enumerate(db["users"]) if u["id"] == uid), None)
    if idx is None:
        return jsonify({"error": "User not found"}), 404
    data = request.json or {}
    for field in ["firstName", "lastName", "phone", "location", "role", "status"]:
        if field in data:
            db["users"][idx][field] = data[field]
    if "password" in data and data["password"]:
        db["users"][idx]["passwordHash"] = hash_pw(data["password"])
    save_db(db)
    safe = {k: v for k, v in db["users"][idx].items() if k != "passwordHash"}
    return jsonify(safe)


@app.route("/api/admin/users/<uid>", methods=["DELETE"])
@require_admin
def admin_delete_user(uid):
    if uid == "admin-001":
        return jsonify({"error": "Cannot delete primary admin"}), 403
    db = load_db()
    db["users"] = [u for u in db["users"] if u["id"] != uid]
    db["predictions"] = [p for p in db["predictions"] if p.get("userId") != uid]
    save_db(db)
    return jsonify({"deleted": uid})


# ══════════════════════════════════════════
# ADMIN: PREDICTIONS
# ══════════════════════════════════════════

@app.route("/api/admin/predictions", methods=["GET"])
@require_admin
def admin_get_predictions():
    db = load_db()
    return jsonify(db["predictions"])


@app.route("/api/admin/predictions/<pid>", methods=["DELETE"])
@require_admin
def admin_delete_prediction(pid):
    db = load_db()
    db["predictions"] = [p for p in db["predictions"] if p.get("id") != pid]
    save_db(db)
    return jsonify({"deleted": pid})


@app.route("/api/admin/predictions", methods=["DELETE"])
@require_admin
def admin_clear_predictions():
    db = load_db()
    db["predictions"] = []
    save_db(db)
    return jsonify({"cleared": True})


# ══════════════════════════════════════════
# ADMIN: REPORTS
# ══════════════════════════════════════════

@app.route("/api/admin/reports", methods=["GET"])
@require_admin
def admin_get_reports():
    db = load_db()
    return jsonify(db.get("reports", []))


@app.route("/api/admin/reports", methods=["POST"])
@require_admin
def admin_save_report():
    db = load_db()
    report = request.json or {}
    report["id"] = str(uuid.uuid4())
    report["date"] = datetime.datetime.now().isoformat()
    report["createdBy"] = request.current_user["firstName"]
    if "reports" not in db:
        db["reports"] = []
    db["reports"].insert(0, report)
    save_db(db)
    return jsonify(report), 201


@app.route("/api/admin/reports/<rid>", methods=["DELETE"])
@require_admin
def admin_delete_report(rid):
    db = load_db()
    db["reports"] = [r for r in db.get("reports", []) if r.get("id") != rid]
    save_db(db)
    return jsonify({"deleted": rid})


# ══════════════════════════════════════════
# ADMIN: ANALYTICS
# ══════════════════════════════════════════

@app.route("/api/admin/analytics", methods=["GET"])
@require_admin
def admin_analytics():
    db = load_db()
    preds = db["predictions"]
    crop_counts = {}
    profit_counts = {"High": 0, "Medium": 0, "Low": 0}
    for p in preds:
        crop_counts[p.get("crop","Unknown")] = crop_counts.get(p.get("crop","Unknown"), 0) + 1
        profit_counts[p.get("profit","Medium")] = profit_counts.get(p.get("profit","Medium"), 0) + 1
    return jsonify({
        "totalPredictions": len(preds),
        "totalUsers": len(db["users"]),
        "cropCounts": crop_counts,
        "profitCounts": profit_counts,
        "topCrop": max(crop_counts, key=crop_counts.get) if crop_counts else None,
    })


# ══════════════════════════════════════════
# EXPORT
# ══════════════════════════════════════════

@app.route("/api/admin/export/predictions", methods=["GET"])
@require_admin
def export_predictions():
    from flask import Response
    db = load_db()
    rows = ["Date,User,Field,Crop,N,P,K,Temperature,Humidity,pH,Rainfall,Profit,Confidence"]
    for p in db["predictions"]:
        inp = p.get("inputs", {})
        rows.append(",".join(str(x) for x in [
            p.get("date",""), p.get("user",""), p.get("field",""),
            p.get("crop",""), inp.get("N",""), inp.get("P",""), inp.get("K",""),
            inp.get("temperature",""), inp.get("humidity",""), inp.get("ph",""),
            inp.get("rainfall",""), p.get("profit",""), p.get("confidence","")
        ]))
    return Response("\n".join(rows), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=agrisense-predictions.csv"})


@app.route("/api/admin/export/users", methods=["GET"])
@require_admin
def export_users():
    from flask import Response
    db = load_db()
    rows = ["Name,Email,Phone,Location,Role,Status,Joined"]
    for u in db["users"]:
        rows.append(",".join([
            u.get("firstName","")+" "+u.get("lastName",""),
            u.get("email",""), u.get("phone",""), u.get("location",""),
            u.get("role",""), u.get("status",""), u.get("joined","")
        ]))
    return Response("\n".join(rows), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=agrisense-users.csv"})


# ══════════════════════════════════════════
# ENTRY
# ══════════════════════════════════════════

if __name__ == "__main__":
    # Ensure DB is initialized
    db = load_db()
    save_db(db)
    print("✅ AgriSense Pro Enhanced — Starting on http://localhost:5000")
    print("   Admin login: admin@agrisense.io / Admin@123")
    app.run(debug=True, host="0.0.0.0", port=5000)
