"""
Synthetic Student Dataset Generator
Generates 2000 realistic student records with correlated features
"""
import numpy as np
import pandas as pd
np.random.seed(42)

N = 2000

gender = np.random.choice(["M", "F", "Other"], N, p=[0.48, 0.48, 0.04])
school_type = np.random.choice(["Govt", "Private", "Semi-Govt"], N, p=[0.45, 0.35, 0.20])
parent_edu = np.random.choice(["Below_10th", "HSC", "UG", "PG", "PhD"], N, p=[0.15, 0.20, 0.35, 0.20, 0.10])

prior_gpa = np.clip(np.random.normal(6.5, 1.5, N), 2.0, 10.0)
attendance_pct = np.clip(prior_gpa * 7 + np.random.normal(0, 8, N), 30, 100)
study_hours_wk = np.clip(prior_gpa * 1.5 + np.random.normal(0, 3, N), 0, 30)
quiz_avg = np.clip(prior_gpa * 7 + np.random.normal(0, 10, N), 20, 100)
assign_avg = np.clip(quiz_avg * 0.9 + np.random.normal(0, 8, N), 20, 100)
midterm = np.clip(prior_gpa * 7.5 + np.random.normal(0, 12, N), 20, 100)
on_time_submit_pct = np.clip(attendance_pct * 0.85 + np.random.normal(0, 10, N), 20, 100)
lms_logins_wk = np.clip(study_hours_wk * 0.6 + np.random.normal(0, 2, N), 0, 20)
forum_posts = np.clip(np.random.poisson(lms_logins_wk * 0.5), 0, 30).astype(float)
commute_min = np.clip(np.random.exponential(30, N), 5, 120)

# Final score based on weighted features
final_score = (
    0.25 * midterm +
    0.20 * assign_avg +
    0.15 * quiz_avg +
    0.15 * attendance_pct +
    0.10 * prior_gpa * 10 +
    0.08 * on_time_submit_pct +
    0.07 * study_hours_wk * 3
) / 1.0
final_score = np.clip(final_score + np.random.normal(0, 5, N), 20, 100)

def grade_band(s):
    if s >= 85: return "A"
    elif s >= 70: return "B"
    elif s >= 55: return "C"
    elif s >= 40: return "D"
    else: return "F"

final_grade_band = [grade_band(s) for s in final_score]
passed = (final_score >= 40).astype(int)

df = pd.DataFrame({
    "student_id": [f"STU{i:04d}" for i in range(1, N+1)],
    "gender": gender,
    "school_type": school_type,
    "prior_gpa": prior_gpa.round(2),
    "attendance_pct": attendance_pct.round(1),
    "quiz_avg": quiz_avg.round(1),
    "assign_avg": assign_avg.round(1),
    "midterm": midterm.round(1),
    "study_hours_wk": study_hours_wk.round(1),
    "on_time_submit_pct": on_time_submit_pct.round(1),
    "lms_logins_wk": lms_logins_wk.round(1),
    "forum_posts": forum_posts,
    "parent_edu": parent_edu,
    "commute_min": commute_min.round(1),
    "final_score": final_score.round(1),
    "final_grade_band": final_grade_band,
    "passed": passed
})

df.to_csv("students.csv", index=False)
print(f"Generated {N} student records")
print(df["passed"].value_counts())
print(df["final_grade_band"].value_counts())
