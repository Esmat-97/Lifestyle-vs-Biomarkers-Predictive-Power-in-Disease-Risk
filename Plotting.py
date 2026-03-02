import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_curve, auc



# عدد العينات
n = 500

# Lifestyle factors
age = np.random.randint(30, 80, n)                # العمر
bmi = np.round(np.random.normal(27, 4, n), 1)     # مؤشر كتلة الجسم
smoking = np.random.choice([0, 1], size=n, p=[0.7, 0.3])  # 0 = غير مدخن، 1 = مدخن
exercise = np.random.randint(0, 5, n)             # عدد مرات الرياضة في الأسبوع
sleep_hours = np.round(np.random.normal(7, 1.5, n), 1)    # ساعات النوم

# Biomarkers
glucose = np.round(np.random.normal(100, 15, n), 1)       # مستوى الجلوكوز
cholesterol = np.round(np.random.normal(200, 30, n), 1)   # الكوليسترول
crp = np.round(np.random.normal(3, 1.2, n), 2)            # بروتين CRP (التهاب)
il6 = np.round(np.random.normal(5, 2, n), 2)              # IL-6

# Outcome (مرض أو لا) - نحاكيه بناءً على بعض العوامل
risk_score = (0.03*age + 0.2*bmi + 15*smoking + 0.5*exercise*(-1) 
              + 0.05*glucose + 0.04*cholesterol + 0.5*crp + 0.3*il6)

# نحول الـ risk score إلى احتمالية مرض
prob = 1 / (1 + np.exp(-0.05*(risk_score - 50)))
disease = np.random.binomial(1, prob)

# بناء الـ DataFrame
df = pd.DataFrame({
    "Age": age,
    "BMI": bmi,
    "Smoking": smoking,
    "Exercise": exercise,
    "SleepHours": sleep_hours,
    "Glucose": glucose,
    "Cholesterol": cholesterol,
    "CRP": crp,
    "IL6": il6,
    "DiseaseStatus": disease
})

print(df.head())







# قراءة البيانات
df.to_csv("data.csv", index=False)
df = pd.read_csv("data.csv")

# مصفوفة الارتباط
corr = df.corr()
# رسم heatmap
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.savefig("Heat Correlation map.png")
plt.show()









correlations = df[["Smoking","BMI","SleepHours","DiseaseStatus"]].corr()["DiseaseStatus"].drop("DiseaseStatus")

plt.figure(figsize=(8,6))
sns.barplot(x=correlations.index, y=correlations.values, color="gray")
plt.title("Correlation with DiseaseStatus")
plt.ylabel("Correlation Coefficient")
plt.savefig("Correlation Coefficient.png")
plt.show()








plt.figure(figsize=(12,6))

# Boxplot
plt.subplot(1,2,1)
sns.boxplot(x='DiseaseStatus', y='BMI', data=df)
plt.xticks([0,1], ['Healthy','Alzheimer'])
plt.xlabel("DiseaseStatus")
plt.ylabel("BMI Score")
plt.title("BMI Distribution (Boxplot)")

# Violin Plot
plt.subplot(1,2,2)
sns.violinplot(x='DiseaseStatus', y='BMI', data=df)
plt.xticks([0,1], ['Healthy','Alzheimer'])
plt.xlabel("DiseaseStatus")
plt.ylabel("BMI Score")
plt.title("BMI Distribution (Violin Plot)")



plt.tight_layout()
plt.savefig("BMI Distribution (Violin Plot).png")
plt.show()








plt.figure(figsize=(12,6))

# Boxplot
plt.subplot(1,2,1)
sns.boxplot(x='DiseaseStatus', y='SleepHours', data=df)
plt.xticks([0,1], ['Healthy','Alzheimer'])
plt.xlabel("DiseaseStatus")
plt.ylabel("SleepHours Score")
plt.title("SleepHours Distribution (Boxplot)")

# Violin Plot
plt.subplot(1,2,2)
sns.violinplot(x='DiseaseStatus', y='SleepHours', data=df)
plt.xticks([0,1], ['Healthy','Alzheimer'])
plt.xlabel("DiseaseStatus")
plt.ylabel("SleepHours Score")
plt.title("SleepHours Distribution (Violin Plot)")



plt.tight_layout()
plt.savefig("SleepHours Distribution (Violin Plot).png")
plt.show()








plt.figure(figsize=(12,6))

# Boxplot
plt.subplot(1,2,1)
sns.boxplot(x='DiseaseStatus', y='Smoking', data=df)
plt.xticks([0,1], ['Healthy','Alzheimer'])
plt.xlabel("DiseaseStatus")
plt.ylabel("Smoking (0=Non-Smoker, 1=Smoker)")
plt.title("Smoking Distribution (Boxplot)")

# Violin Plot
plt.subplot(1,2,2)
sns.violinplot(x='DiseaseStatus', y='Smoking', data=df)
plt.xticks([0,1], ['Healthy','Alzheimer'])
plt.xlabel("DiseaseStatus")
plt.ylabel("Smoking (0=Non-Smoker, 1=Smoker)")
plt.title("Smoking Distribution (Violin Plot)")

plt.tight_layout()
plt.savefig("Smoking Distribution.png")
plt.show()














X = df[["Smoking","BMI","SleepHours"]]
y = df["DiseaseStatus"]

model = LogisticRegression()
model.fit(X, y)

importance = model.coef_[0]
for feature, coef in zip(X.columns, importance):
    print(feature, coef)



from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# اختيار الـ features والـ target
X = df[["Smoking","BMI","SleepHours"]]
y = df["DiseaseStatus"]

# تقسيم البيانات إلى تدريب واختبار
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Scaling للبيانات
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# بناء النموذج مع موازنة الفئات
log_model = LogisticRegression(max_iter=500, solver='lbfgs', class_weight='balanced')
log_model.fit(X_train_scaled, y_train)

# التنبؤ على بيانات الاختبار
y_pred_log = log_model.predict(X_test_scaled)

# تقرير الأداء مع zero_division=1 لتجنب التحذير
print("Logistic Regression Report:")
print(classification_report(y_test, y_pred_log, zero_division=1))

# تفسير الأهمية (coefficients)
print("\nFeature Importance (Coefficients):")
for feature, coef in zip(X.columns, log_model.coef_[0]):
    print(f"{feature}: {coef:.4f}")






