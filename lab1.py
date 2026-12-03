import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


df = pd.read_csv("employee_data.csv")

print(f"Shape: {df.shape}")
print("\nMissing values per column:")
print(df.isnull().sum())
print(f"\nDuplicate rows: {df.duplicated().sum()}")



df["HireDate"] = pd.to_datetime(df["HireDate"])
df["TenureYears"] = (pd.Timestamp("2024-01-01") - df["HireDate"]).dt.days / 365.25

Q1, Q3 = df["Salary"].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df["Salary"] = df["Salary"].clip(lower_bound, upper_bound)
print(f"\nSalary IQR bounds: [{lower_bound:,.0f}, {upper_bound:,.0f}]")

edu_order = {
    "High School": 1,
    "Associate": 2,
    "Bachelor": 3,
    "Master": 4,
    "PhD": 5
}
df["EducationLevel"] = df["Education"].map(edu_order)

dept_salary = df.groupby("Department")["Salary"].mean().sort_values(ascending=False)
print("\n--- Average Salary by Department ---")
print(dept_salary.round(2))


edu_perf = df.groupby("Education")["PerformanceScore"].mean()
print("\n--- Average Performance Score by Education ---")
print(edu_perf.round(2))


cols = ["Age", "Salary", "PerformanceScore", "YearsExperience", "TrainingHours", "EducationLevel"]
corr = df[cols].corr()
print("\n--- Correlation Matrix ---")
print(corr.round(3))


status_dist = df["Status"].value_counts()
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Lab 1 — Employee Data Analytics Dashboard", fontsize=16, fontweight="bold")

dept_salary_sorted = dept_salary.sort_values(ascending=True)
axes[0, 0].barh(dept_salary_sorted.index, dept_salary_sorted.values, color="steelblue")
axes[0, 0].set_title("Average Salary by Department")
axes[0, 0].set_xlabel("Salary (USD)")

axes[0, 1].hist(df["PerformanceScore"], bins=15, color="coral", edgecolor="black")
axes[0, 1].set_title("Distribution of Performance Scores")
axes[0, 1].set_xlabel("Performance Score")
axes[0, 1].set_ylabel("Frequency")

axes[1, 0].scatter(df["YearsExperience"], df["Salary"], alpha=0.5, color="seagreen")
axes[1, 0].set_title("Salary vs Years of Experience")
axes[1, 0].set_xlabel("Years of Experience")
axes[1, 0].set_ylabel("Salary (USD)")

axes[1, 1].pie(
    status_dist.values,
    labels=status_dist.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=["#4CAF50", "#F44336", "#2196F3"]
)
axes[1, 1].set_title("Employee Status Distribution")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("lab1_dashboard.png", dpi=150)
plt.show()