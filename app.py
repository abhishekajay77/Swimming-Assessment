# app.py
"""
Advanced Swimming Dashboard - Fixed and merged
- Single file, SQLite backend
- CSV upload/merge preserved
- Inline edit via st.data_editor when available; fallback to forms
- Column manager (add / rename / delete) with protections
- Attendance module (add records) + attendance analytics
- Deterministic total_score & Overall label
- ML training/prediction using RandomForest (requires >= 10 labeled rows)
- Student monthly compact graph and textual suggestions
- No DataFrame.append usage; all try blocks closed, proper indentation
"""

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from datetime import date

# --------------
# Configuration
# --------------
DB_FILE = "swimming.db"
MODEL_FILE = "swim_model.pkl"
ML_THRESHOLD = 10  # number of labeled rows required to train

# --------------
# Database helpers
# --------------
def get_conn():
    # check_same_thread False for multi-access in streamlit
    return sqlite3.connect(DB_FILE, check_same_thread=False)

def ensure_db():
    conn = get_conn()
    cur = conn.cursor()
    # students table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        age INTEGER,
        class TEXT,
        division TEXT,
        month TEXT,
        lap_time REAL,
        kick_score REAL,
        arm_score REAL,
        breath_score REAL,
        total_score REAL,
        overall TEXT,
        attendance INTEGER,
        custom_feedback TEXT
    )
    """)
    # attendance table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER,
        date TEXT,
        present INTEGER,
        notes TEXT,
        FOREIGN KEY(student_id) REFERENCES students(id)
    )
    """)
    conn.commit()
    conn.close()

def load_students_df() -> pd.DataFrame:
    ensure_db()
    conn = get_conn()
    df = pd.read_sql_query("SELECT * FROM students", conn)
    conn.close()
    expected = ["id","name","age","class","division","month","lap_time","kick_score","arm_score","breath_score","total_score","overall","attendance","custom_feedback"]
    for c in expected:
        if c not in df.columns:
            df[c] = np.nan
    # normalize id dtype
    if "id" in df.columns:
        try:
            df["id"] = pd.to_numeric(df["id"], errors="coerce").astype(pd.Int64Dtype())
        except Exception:
            pass
    return df

def save_students_df(df: pd.DataFrame):
    ensure_db()
    df_out = df.copy()
    # convert nullable Int64 to plain python objects for sqlite
    if "id" in df_out.columns:
        df_out["id"] = df_out["id"].astype(object).where(~df_out["id"].isna(), None)
    conn = get_conn()
    df_out.to_sql("students", conn, if_exists="replace", index=False)
    conn.close()

def load_attendance_df() -> pd.DataFrame:
    ensure_db()
    conn = get_conn()
    df = pd.read_sql_query("SELECT * FROM attendance", conn)
    conn.close()
    expected = ["id","student_id","date","present","notes"]
    for c in expected:
        if c not in df.columns:
            df[c] = np.nan
    return df

def save_attendance_df(df: pd.DataFrame):
    ensure_db()
    df_out = df.copy()
    conn = get_conn()
    df_out.to_sql("attendance", conn, if_exists="replace", index=False)
    conn.close()

# --------------
# Utility functions
# --------------
def safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return float(default)
        return float(x)
    except Exception:
        return float(default)

def compute_total_for_row(row):
    lap = safe_float(row.get("lap_time", np.nan))
    kick = safe_float(row.get("kick_score", np.nan))
    arm = safe_float(row.get("arm_score", np.nan))
    breath = safe_float(row.get("breath_score", np.nan))
    # Normalize lap: lower is better. Map roughly 30->10, 100->0
    lap_norm = max(0.0, min(10.0, (100.0 - lap) / 7.0))
    total = lap_norm * 0.4 + kick * 0.2 + arm * 0.2 + breath * 0.2
    return round(float(total), 3)

def total_to_label(total):
    try:
        t = float(total)
    except Exception:
        return "Unknown"
    if t >= 8.5:
        return "Excellent"
    if t >= 7.0:
        return "Good"
    if t >= 5.0:
        return "Average"
    return "Poor"

# --------------
# ML helpers
# --------------
def prepare_ml(df: pd.DataFrame):
    if "overall" not in df.columns:
        return None, None, None
    df2 = df.copy()
    df2 = df2[~df2["overall"].isna() & (df2["overall"] != "")]
    if len(df2) < ML_THRESHOLD:
        return None, None, None
    features = ["age","lap_time","kick_score","arm_score","breath_score"]
    for f in features:
        if f not in df2.columns:
            df2[f] = 0
    X = df2[features].fillna(0).astype(float)
    y = df2["overall"].astype(str)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    return X, y_enc, le

def train_model(df: pd.DataFrame):
    res = prepare_ml(df)
    if res[0] is None:
        return False, 0.0, 0
    X, y_enc, le = res
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X, y_enc)
    joblib.dump({"model": model, "le": le}, MODEL_FILE)
    preds = model.predict(X)
    acc = (preds == y_enc).mean()
    return True, float(acc), len(X)

def load_model():
    if os.path.exists(MODEL_FILE):
        try:
            obj = joblib.load(MODEL_FILE)
            return obj.get("model"), obj.get("le")
        except Exception:
            return None, None
    return None, None

def suggest_overall(df: pd.DataFrame):
    model, le = load_model()
    df2 = df.copy()
    for idx, row in df2.iterrows():
        if pd.isna(row.get("overall")) or row.get("overall") in [None, "", "Unknown"]:
            suggestion = None
            if model is not None and le is not None:
                try:
                    X = [[ safe_float(row.get("age",0)), safe_float(row.get("lap_time",0)), safe_float(row.get("kick_score",0)), safe_float(row.get("arm_score",0)), safe_float(row.get("breath_score",0)) ]]
                    p = model.predict(X)[0]
                    suggestion = le.inverse_transform([p])[0]
                except Exception:
                    suggestion = None
            if suggestion is None:
                tot = compute_total_for_row(row)
                suggestion = total_to_label(tot)
                df2.at[idx, "total_score"] = tot
            df2.at[idx, "overall"] = suggestion
    return df2

# --------------
# CSV upload/merge (preserve uploader behavior)
# --------------
def merge_uploaded_csv(df_uploaded: pd.DataFrame):
    if df_uploaded is None or df_uploaded.empty:
        return "Uploaded file is empty."
    base = load_students_df()
    # Make sure both have same columns
    for c in base.columns:
        if c not in df_uploaded.columns:
            df_uploaded[c] = np.nan
    for c in df_uploaded.columns:
        if c not in base.columns:
            base[c] = np.nan
    uploaded = df_uploaded.copy()
    # Normalize name columns if present
    if "name" in uploaded.columns:
        uploaded["name"] = uploaded["name"].astype(str).str.strip()
    if "name" in base.columns:
        base["name"] = base["name"].astype(str).str.strip()
    # id-based updates
    if "id" in uploaded.columns:
        uploaded["id"] = pd.to_numeric(uploaded["id"], errors="coerce")
        rows_with_id = uploaded[uploaded["id"].notna()]
        for _, r in rows_with_id.iterrows():
            try:
                rid = int(r["id"])
            except Exception:
                continue
            if base["id"].notna().any() and (rid in base["id"].astype(int).values):
                idx = base[base["id"].astype(int) == rid].index[0]
                for col in uploaded.columns:
                    base.at[idx, col] = r[col]
            else:
                newrow = r.copy()
                newrow["id"] = np.nan
                base = pd.concat([base, pd.DataFrame([newrow])], ignore_index=True)
    # name-based updates/appends
    for _, r in uploaded.iterrows():
        if pd.isna(r.get("id")):
            name = str(r.get("name","")).strip()
            if name == "":
                continue
            matches = base[base["name"].astype(str).str.strip() == name]
            if not matches.empty:
                idx = matches.index[0]
                for col in uploaded.columns:
                    base.at[idx, col] = r[col]
            else:
                newrow = r.copy()
                newrow["id"] = np.nan
                base = pd.concat([base, pd.DataFrame([newrow])], ignore_index=True)
    # assign ids to nulls
    try:
        ids = pd.to_numeric(base["id"], errors="coerce")
        maxid = int(ids.max()) if ids.notna().any() else 0
    except Exception:
        maxid = 0
    for i in base.index:
        if pd.isna(base.at[i, "id"]):
            maxid += 1
            base.at[i, "id"] = int(maxid)
    # ensure numeric columns
    for c in ["age","lap_time","kick_score","arm_score","breath_score","attendance","total_score"]:
        if c in base.columns:
            base[c] = pd.to_numeric(base[c], errors="coerce")
    save_students_df(base)
    return f"Merged {len(uploaded)} rows. DB now has {len(base)} rows."

# --------------
# UI helpers
# --------------
def student_suggestions_text(row):
    lines = []
    lines.append(f"Class/Division: {row.get('class','')}/{row.get('division','')}")
    lines.append(f"Lap time: {row.get('lap_time','')}")
    lines.append(f"Kick: {row.get('kick_score','')}, Arm: {row.get('arm_score','')}, Breath: {row.get('breath_score','')}")
    lines.append(f"Attendance: {row.get('attendance','')}")
    lines.append("")
    lines.append("Suggestions:")
    if safe_float(row.get("lap_time", np.nan)) > 50:
        lines.append("- Improve lap speed (intervals, technique).")
    else:
        lines.append("- Lap speed OK.")
    if safe_float(row.get("kick_score", np.nan)) < 6:
        lines.append("- Work on kick technique.")
    if safe_float(row.get("arm_score", np.nan)) < 6:
        lines.append("- Arm strength/technique exercises.")
    if safe_float(row.get("breath_score", np.nan)) < 6:
        lines.append("- Breathing control drills.")
    return "\n".join(lines)

# --------------
# Build Streamlit UI
# --------------
st.set_page_config(page_title="Advanced Swimming Dashboard", layout="wide")
st.title("🏊 Advanced Swimming Dashboard — Fixed")

# Load data
students_df = load_students_df()
attendance_df = load_attendance_df()

# Top action row
col1, col2, col3 = st.columns([1.2, 1.2, 1.0])

with col1:
    st.subheader("Upload CSV (merge)")
    uploaded = st.file_uploader("Upload CSV to merge", type=["csv"])
    if uploaded is not None:
        try:
            uploaded_df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Error reading uploaded CSV: {e}")
            uploaded_df = None
        if uploaded_df is not None:
            msg = merge_uploaded_csv(uploaded_df)
            st.success(msg)
            students_df = load_students_df()

with col2:
    st.subheader("Model & Suggestions")
    if st.button("Train ML model now"):
        ok, acc, n = train_model(load_students_df())
        if ok:
            st.success(f"Model trained on {n} samples — training accuracy {acc:.2f}")
        else:
            st.info(f"Not enough labeled rows to train (need >= {ML_THRESHOLD}).")
    if st.button("Suggest Overall (apply)"):
        df = load_students_df()
        df = suggest_overall(df)
        save_students_df(df)
        st.success("Suggestions applied to DB.")
        students_df = load_students_df()

with col3:
    st.subheader("Maintenance")
    if st.button("Recompute total_score & auto-fill overall"):
        df = load_students_df()
        for idx, r in df.iterrows():
            tot = compute_total_for_row(r)
            df.at[idx, "total_score"] = tot
            if pd.isna(r.get("overall")) or r.get("overall") in [None, "", "Unknown"]:
                df.at[idx, "overall"] = total_to_label(tot)
        save_students_df(df)
        st.success("Recomputed totals and filled empty Overall labels.")
        students_df = load_students_df()

st.markdown("---")

# Main layout: left = filters & edits, right = detail & analytics
left_col, right_col = st.columns([1.6, 2.4])

with left_col:
    st.header("Filters & Student List")
    students_df = load_students_df()
    class_opts = ["All"] + sorted(students_df["class"].dropna().astype(str).unique().tolist())
    selected_class = st.selectbox("Class filter", class_opts)
    if selected_class != "All":
        div_opts = ["All"] + sorted(students_df[students_df["class"].astype(str) == selected_class]["division"].dropna().astype(str).unique().tolist())
    else:
        div_opts = ["All"] + sorted(students_df["division"].dropna().astype(str).unique().tolist())
    selected_div = st.selectbox("Division filter", div_opts)
    month_opts = ["All"] + sorted(students_df["month"].dropna().astype(str).unique().tolist())
    selected_month = st.selectbox("Month filter", month_opts)

    df_filtered = students_df.copy()
    if selected_class != "All":
        df_filtered = df_filtered[df_filtered["class"].astype(str) == selected_class]
    if selected_div != "All":
        df_filtered = df_filtered[df_filtered["division"].astype(str) == selected_div]
    if selected_month != "All":
        df_filtered = df_filtered[df_filtered["month"].astype(str) == selected_month]

    st.write(f"Students shown: {len(df_filtered)}")
    display_cols = [c for c in ["id","name","class","division","month","lap_time","kick_score","arm_score","breath_score","total_score","overall"] if c in df_filtered.columns]
    st.dataframe(df_filtered[display_cols].reset_index(drop=True), height=300)

    st.markdown("### Edit / Add Student")
    can_data_editor = hasattr(st, "data_editor")
    if can_data_editor:
        st.info("Edit inline. After finishing edits, click 'Save edits' to persist.")
        edited = st.data_editor(df_filtered.reset_index(drop=True), num_rows="dynamic", use_container_width=True)
        if st.button("Save edits"):
            try:
                master = load_students_df()
                for _, row in edited.iterrows():
                    rid = row.get("id", None)
                    name = str(row.get("name","")).strip()
                    if pd.notna(rid):
                        mask = master["id"].astype(str) == str(int(rid))
                        if mask.any():
                            idx = master[mask].index[0]
                            for col in edited.columns:
                                master.at[idx, col] = row[col]
                        else:
                            master = pd.concat([master, pd.DataFrame([row])], ignore_index=True)
                    else:
                        if name != "" and (master["name"].astype(str).str.strip() == name).any():
                            idx = master[master["name"].astype(str).str.strip() == name].index[0]
                            for col in edited.columns:
                                master.at[idx, col] = row[col]
                        else:
                            master = pd.concat([master, pd.DataFrame([row])], ignore_index=True)
                # normalize numeric columns
                for c in ["age","lap_time","kick_score","arm_score","breath_score","attendance","total_score"]:
                    if c in master.columns:
                        master[c] = pd.to_numeric(master[c], errors="coerce")
                # assign ids where missing
                ids = pd.to_numeric(master["id"], errors="coerce")
                maxid = int(ids.max()) if ids.notna().any() else 0
                for i in master.index:
                    if pd.isna(master.at[i, "id"]):
                        maxid += 1
                        master.at[i, "id"] = int(maxid)
                save_students_df(master)
                st.success("Edits saved to DB.")
                students_df = load_students_df()
                df_filtered = students_df.copy()
            except Exception as e:
                st.error(f"Save edits failed: {e}")
    else:
        st.info("Your Streamlit version lacks st.data_editor. Use the form below to add/edit a single student.")
        with st.form("single_edit_form"):
            f_name = st.text_input("Name")
            f_age = st.number_input("Age", min_value=1, value=10)
            f_class = st.text_input("Class")
            f_div = st.text_input("Division")
            f_month = st.text_input("Month")
            f_lap = st.number_input("Lap time (sec)", value=0.0, format="%.2f")
            f_kick = st.number_input("Kick score", value=0.0, format="%.2f")
            f_arm = st.number_input("Arm score", value=0.0, format="%.2f")
            f_breath = st.number_input("Breath score", value=0.0, format="%.2f")
            f_att = st.number_input("Attendance (days)", min_value=0, value=0)
            f_feedback = st.text_area("Custom feedback")
            submitted_single = st.form_submit_button("Add / Update")
            if submitted_single:
                try:
                    master = load_students_df()
                    name_strip = str(f_name).strip()
                    if name_strip == "":
                        st.error("Name is required.")
                    else:
                        if (master["name"].astype(str).str.strip() == name_strip).any():
                            idx = master[master["name"].astype(str).str.strip() == name_strip].index[0]
                            master.at[idx, "age"] = int(f_age)
                            master.at[idx, "class"] = f_class
                            master.at[idx, "division"] = f_div
                            master.at[idx, "month"] = f_month
                            master.at[idx, "lap_time"] = float(f_lap)
                            master.at[idx, "kick_score"] = float(f_kick)
                            master.at[idx, "arm_score"] = float(f_arm)
                            master.at[idx, "breath_score"] = float(f_breath)
                            master.at[idx, "attendance"] = int(f_att)
                            master.at[idx, "custom_feedback"] = f_feedback
                            tot = compute_total_for_row(master.loc[idx])
                            master.at[idx, "total_score"] = tot
                            if pd.isna(master.at[idx, "overall"]) or master.at[idx, "overall"] in [None, "", "Unknown"]:
                                master.at[idx, "overall"] = total_to_label(tot)
                            save_students_df(master)
                            st.success("Student updated.")
                        else:
                            newrow = {
                                "id": None, "name": name_strip, "age": int(f_age), "class": f_class, "division": f_div, "month": f_month,
                                "lap_time": float(f_lap), "kick_score": float(f_kick), "arm_score": float(f_arm), "breath_score": float(f_breath),
                                "total_score": None, "overall": None, "attendance": int(f_att), "custom_feedback": f_feedback
                            }
                            master = pd.concat([master, pd.DataFrame([newrow])], ignore_index=True)
                            ids = pd.to_numeric(master["id"], errors="coerce")
                            maxid = int(ids.max()) if ids.notna().any() else 0
                            for i in master.index:
                                if pd.isna(master.at[i, "id"]):
                                    maxid += 1
                                    master.at[i, "id"] = int(maxid)
                            # recompute totals for any missing
                            for idx in master.index:
                                if pd.isna(master.at[idx, "total_score"]):
                                    master.at[idx, "total_score"] = compute_total_for_row(master.loc[idx])
                                    if pd.isna(master.at[idx, "overall"]) or master.at[idx, "overall"] in [None, "", "Unknown"]:
                                        master.at[idx, "overall"] = total_to_label(master.at[idx, "total_score"])
                            save_students_df(master)
                            st.success("Student added.")
                except Exception as e:
                    st.error(f"Form submission failed: {e}") # Corrected error handling

    # Column Manager
    st.markdown("#### Column Manager")
    current_cols = list(load_students_df().columns)
    col_from = st.selectbox("Rename column - from", current_cols, key="col_from")
    new_col_name = st.text_input("Rename to", key="new_col_name")
    if st.button("Rename column"):
        if new_col_name and new_col_name.strip() != "":
            df_tmp = load_students_df()
            if new_col_name in df_tmp.columns:
                st.error("Column already exists.")
            else:
                df_tmp = df_tmp.rename(columns={col_from: new_col_name})
                save_students_df(df_tmp)
                st.success(f"Renamed {col_from} -> {new_col_name}")
                students_df = load_students_df()
        else:
            st.warning("Enter a valid column name to rename.")

    deletable = [c for c in current_cols if c not in ["id","name"]]
    col_delete = st.selectbox("Delete column", ["None"] + deletable, key="col_delete")
    if st.button("Delete column"):
        if col_delete != "None":
            df_tmp = load_students_df()
            if col_delete in df_tmp.columns:
                df_tmp = df_tmp.drop(columns=[col_delete], errors="ignore")
                save_students_df(df_tmp)
                st.success(f"Deleted column {col_delete}")
                students_df = load_students_df()
            else:
                st.error("Column not found.")

with right_col:
    st.header("Student Detail & Analytics")
    students_df = load_students_df()
    names = sorted(students_df["name"].dropna().astype(str).unique().tolist())
    selected_name = st.selectbox("Select student", [""] + names, key="detail_name")
    if selected_name:
        records = students_df[students_df["name"].astype(str).str.strip() == selected_name].sort_values("month")
        if records.empty:
            st.info("No records for this student.")
        else:
            latest = records.iloc[-1]
            st.subheader(f"{latest.get('name','')} — Summary")
            st.write(f"- Class / Division: {latest.get('class','')}/{latest.get('division','')}")
            st.write(f"- Age: {latest.get('age','')}")
            st.write(f"- Month: {latest.get('month','')}")
            st.write(f"- Lap time: {latest.get('lap_time','')}")
            st.write(f"- Kick: {latest.get('kick_score','')}, Arm: {latest.get('arm_score','')}, Breath: {latest.get('breath_score','')}")
            st.write(f"- Attendance: {latest.get('attendance','')}")
            st.write(f"- Overall: {latest.get('overall','')}")
            if pd.notna(latest.get('custom_feedback')) and str(latest.get('custom_feedback')).strip() != "":
                st.write("**Coach note:**", latest.get('custom_feedback'))

            # ML prediction if model available
            model, le = load_model()
            if model is not None and le is not None:
                try:
                    Xs = [[ safe_float(latest.get("age",0)), safe_float(latest.get("lap_time",0)), safe_float(latest.get("kick_score",0)), safe_float(latest.get("arm_score",0)), safe_float(latest.get("breath_score",0)) ]]
                    pred_enc = model.predict(Xs)[0]
                    pred_label = le.inverse_transform([pred_enc])[0]
                    st.success(f"ML prediction (Overall): {pred_label}")
                except Exception as e:
                    st.error(f"Prediction error: {e}")
            else:
                st.info("ML model not trained (train when enough labeled rows).")

            # compact monthly graph
            try:
                hist = records.copy()
                if "total_score" in hist.columns:
                    hist["total_score"] = pd.to_numeric(hist["total_score"], errors="coerce").fillna(0)
                else:
                    hist["total_score"] = hist.apply(compute_total_for_row, axis=1)
                hist["month_parsed"] = pd.to_datetime(hist["month"], errors="coerce")
                if hist["month_parsed"].notna().any():
                    hist = hist.sort_values("month_parsed")
                    xvals = hist["month_parsed"].dt.strftime("%Y-%m")
                else:
                    hist = hist.sort_index()
                    xvals = list(range(len(hist)))
                fig, ax = plt.subplots(figsize=(4,2))
                ax.plot(xvals, hist["total_score"], marker="o", linewidth=1)
                ax.set_title(f"{selected_name} — Total score")
                ax.set_ylabel("Total")
                ax.tick_params(axis='x', labelrotation=45, labelsize=7)
                ax.grid(True, linewidth=0.3)
                st.pyplot(fig)
                scores = hist["total_score"].astype(float).values
                note = "Insufficient history"
                if len(scores) >= 2:
                    slope = scores[-1] - scores[0]
                    if slope > 0.5:
                        note = "Improving — keep training"
                    elif slope < -0.5:
                        note = "Declining — review training/attendance"
                    else:
                        note = "Stable"
                st.info("Trend: " + note)
            except Exception as e:
                st.error(f"Graph error: {e}")

            # suggestions text
            st.subheader("Suggestions")
            st.text(student_suggestions_text(latest))

    # Attendance section
    st.markdown("---")
    st.header("Attendance")
    attendance_df = load_attendance_df()
    if st.checkbox("Add attendance for a date"):
        att_date = st.date_input("Date", value=date.today())
        students_list = students_df[["id","name"]].dropna()
        students_list = students_list.rename(columns={"id":"student_id","name":"Name"})
        students_list["present"] = 1
        students_list["notes"] = ""
        if hasattr(st, "data_editor"):
            att_edit = st.data_editor(students_list, num_rows="dynamic", use_container_width=True)
            if st.button("Save attendance"):
                try:
                    a = load_attendance_df()
                    for _, r in att_edit.iterrows():
                        sid = int(r["student_id"])
                        mask = (a["student_id"].astype(str) == str(sid)) & (a["date"] == str(att_date))
                        if mask.any():
                            idx = a[mask].index[0]
                            a.at[idx, "present"] = int(r["present"])
                            a.at[idx, "notes"] = r.get("notes","")
                        else:
                            newrow = {"id": None, "student_id": sid, "date": str(att_date), "present": int(r["present"]), "notes": r.get("notes","")}
                            a = pd.concat([a, pd.DataFrame([newrow])], ignore_index=True)
                    ids = pd.to_numeric(a["id"], errors="coerce")
                    maxid = int(ids.max()) if ids.notna().any() else 0
                    for i in a.index:
                        if pd.isna(a.at[i, "id"]):
                            maxid += 1
                            a.at[i, "id"] = int(maxid)
                    save_attendance_df(a)
                    st.success("Attendance saved.")
                except Exception as e:
                    st.error(f"Attendance save error: {e}")
        else:
            st.info("data_editor not available; please import attendance.csv manually.")

    # Attendance analytics
    st.subheader("Attendance analytics (current filter)")
    if not attendance_df.empty and not df_filtered.empty:
        try:
            att_group = attendance_df.groupby("student_id")["present"].mean().reset_index().rename(columns={"present":"attendance_rate"})
            merged = df_filtered.merge(att_group, left_on="id", right_on="student_id", how="left")
            merged["attendance_rate"] = merged["attendance_rate"].fillna(0.0)
            class_avg = merged["attendance_rate"].mean() * 100
            st.write(f"Class average attendance: {class_avg:.1f}%")
            low = merged.nsmallest(5, "attendance_rate")[["name","attendance_rate"]]
            if not low.empty:
                st.write("Lowest attendance (top 5)")
                st.dataframe(low)
        except Exception as e:
            st.error(f"Attendance analytics error: {e}")

st.markdown("---")
st.caption("Data stored in local SQLite: " + DB_FILE + "  •  Model file: " + MODEL_FILE)
