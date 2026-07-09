import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd
import os

THIS_FILE_PATH = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(THIS_FILE_PATH, 'production_gb_model.pkl')

BINARY_FEATURES = [
    'HighBP', 'HighChol', 'CholCheck', 'Smoker', 'Stroke', 'HeartDiseaseorAttack', 
    'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare', 
    'NoDocbcCost', 'DiffWalk'
]

FEATURE_DESCRIPTIONS = {
    'HighBP': 'Adults who have been told they have high blood pressure.',
    'HighChol': 'Have you EVER been told that your blood cholesterol is high?',
    'CholCheck': 'Cholesterol check within past five years.',
    'BMI': 'Body Mass Index (BMI).\nEnter Height (cm) and Weight (kg). The app calculates BMI for you.',
    'Smoker': 'Have you smoked at least 100 cigarettes in your entire life?',
    'Stroke': '(Ever told) you had a stroke.',
    'HeartDiseaseorAttack': 'Reported having coronary heart disease (CHD) or myocardial infarction (MI).',
    'PhysActivity': 'Physical activity or exercise during the past 30 days.',
    'Fruits': 'Consume Fruit 1 or more times per day.',
    'Veggies': 'Consume Vegetables 1 or more times per day.',
    'HvyAlcoholConsump': 'Heavy drinkers (men >14 drinks/week, women >7 drinks/week).',
    'AnyHealthcare': 'Have any kind of health care coverage?',
    'NoDocbcCost': 'Needed to see a doctor in past 12 months but could not due to cost?',
    'GenHlth': 'General health rating.\nValue: (Scale 1 = Excellent ~ 5 = Poor)',
    'MentHlth': 'Days during the past 30 days mental health was not good.\nValue: (0 ~ 30)',
    'PhysHlth': 'Days during the past 30 days physical health was not good.\nValue: (0 ~ 30)',
    'DiffWalk': 'Serious difficulty walking or climbing stairs?',
    'Sex': 'Indicate sex of respondent.',
    'Age': 'Enter your actual age in years (e.g., 45).',
    'Education': 'Highest grade or year of school completed.\nValue: (Scale 1 ~ 6)',
    'Income': 'Income scale 1-8.\nValue: (Scale 1 ~ 8)\nExample: 1 = <$10,000, 5 = <$35,000, 8 = $75,000+'
}

def get_age_category(age_val):
    if age_val < 25: return 1
    elif 25 <= age_val <= 29: return 2
    elif 30 <= age_val <= 34: return 3
    elif 35 <= age_val <= 39: return 4
    elif 40 <= age_val <= 44: return 5
    elif 45 <= age_val <= 49: return 6
    elif 50 <= age_val <= 54: return 7
    elif 55 <= age_val <= 59: return 8
    elif 60 <= age_val <= 64: return 9
    elif 65 <= age_val <= 69: return 10
    elif 70 <= age_val <= 74: return 11
    elif 75 <= age_val <= 79: return 12
    else: return 13

def show_result_window(percentage):
    top = tk.Toplevel()
    top.title("Assessment Result")
    top.geometry("400x250")
    top.configure(bg="#F4F6F9")
    
    if percentage < 40:
        risk_level = "LOW RISK"
        color = "#27AE60" # Green
    elif percentage <= 70:
        risk_level = "MODERATE RISK"
        color = "#D4AC0D" # Darker Yellow/Gold
    else:
        risk_level = "HIGH RISK"
        color = "#C0392B" # Red
        
    tk.Label(top, text="Prediction Complete", font=("Segoe UI", 12), bg="#F4F6F9", fg="#2C3E50").pack(pady=(25, 5))
    tk.Label(top, text=f"{percentage:.1f}%", font=("Segoe UI", 42, "bold"), fg=color, bg="#F4F6F9").pack()
    tk.Label(top, text=risk_level, font=("Segoe UI", 16, "bold"), fg=color, bg="#F4F6F9").pack(pady=(0, 25))
    
    tk.Button(top, text="Dismiss", command=top.destroy, font=("Segoe UI", 10), width=15, cursor="hand2").pack()

def main():
    if not os.path.exists(MODEL_PATH):
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Error", f"Model file '{MODEL_PATH}' not found.\nPlease run the Jupyter Notebook first!")
        return

    try:
        model = joblib.load(MODEL_PATH)
        feature_names = model.feature_names_in_
    except Exception as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Error", f"Failed to load model.\n{e}")
        return

    root = tk.Tk()
    root.title("AI Diabetes Risk Assessment")
    root.geometry("800x650")
    root.configure(bg="#F4F6F9")

    style = ttk.Style()
    if 'clam' in style.theme_names():
        style.theme_use('clam')
    
    style.configure('TLabel', background='#F4F6F9', font=('Segoe UI', 10))
    style.configure('Header.TLabel', font=('Segoe UI', 20, 'bold'), foreground='#2C3E50')
    style.configure('Disclaimer.TLabel', font=('Segoe UI', 10, 'italic'), foreground='#C0392B', background='#F4F6F9')
    
    ttk.Label(root, text="Diabetes Risk Assessment", style='Header.TLabel').pack(pady=(20, 5))
    
    disclaimer = "⚠️ DISCLAIMER: This is not a medical statement or diagnosis.\nIt is a simulation demonstrating how machine learning models can be used in healthcare."
    ttk.Label(root, text=disclaimer, style='Disclaimer.TLabel', justify=tk.CENTER).pack(pady=(0, 15))

    entries = {}
    
    container = tk.Frame(root, bg="#F4F6F9")
    container.pack(fill=tk.BOTH, expand=True, padx=30, pady=5)
    
    left_frame = tk.Frame(container, bg="#F4F6F9")
    left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 20))
    
    right_frame = tk.Frame(container, bg="#F4F6F9")
    right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(20, 0))

    half_point = len(feature_names) / 2
    for i, feature in enumerate(feature_names):
        parent_frame = left_frame if i < half_point else right_frame
        
        row = tk.Frame(parent_frame, bg="#F4F6F9")
        row.pack(side=tk.TOP, fill=tk.X, pady=6)
        
        lbl_text = feature + ":"
        if feature == 'BMI': lbl_text = "Height / Weight:"
        elif feature == 'Age': lbl_text = "Age (years):"
        
        lbl = ttk.Label(row, text=lbl_text, width=18, anchor='w')
        lbl.pack(side=tk.LEFT)
        
        btn_help = tk.Button(row, text="?", command=lambda f=feature: messagebox.showinfo(f"Feature: {f}", FEATURE_DESCRIPTIONS.get(f, "No description available.")), bg="#BDC3C7", fg="black", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), width=3, cursor="hand2")
        btn_help.pack(side=tk.RIGHT, padx=(5, 0))
        
        if feature == 'BMI':
            sub = tk.Frame(row, bg="#F4F6F9")
            sub.pack(side=tk.RIGHT, expand=tk.YES, fill=tk.X)
            ent_h = ttk.Entry(sub, width=5)
            ent_h.pack(side=tk.LEFT, padx=(0, 2))
            ttk.Label(sub, text="cm", background="#F4F6F9").pack(side=tk.LEFT)
            ent_w = ttk.Entry(sub, width=5)
            ent_w.pack(side=tk.LEFT, padx=(5, 2))
            ttk.Label(sub, text="kg", background="#F4F6F9").pack(side=tk.LEFT)
            entries['Height_cm'] = ent_h
            entries['Weight_kg'] = ent_w
        elif feature == 'Age':
            ent_a = ttk.Entry(row, width=12)
            ent_a.pack(side=tk.RIGHT, expand=tk.YES, fill=tk.X)
            entries['Age_years'] = ent_a
        elif feature == 'Sex':
            cb = ttk.Combobox(row, values=["F", "M"], state="readonly", width=10)
            cb.set("M")
            cb.pack(side=tk.RIGHT, expand=tk.YES, fill=tk.X)
            entries['Sex'] = cb
        elif feature in BINARY_FEATURES:
            cb = ttk.Combobox(row, values=["No", "Yes"], state="readonly", width=10)
            cb.set("No")
            cb.pack(side=tk.RIGHT, expand=tk.YES, fill=tk.X)
            entries[feature] = cb
        else:
            ent = ttk.Entry(row, width=12)
            ent.pack(side=tk.RIGHT, expand=tk.YES, fill=tk.X)
            entries[feature] = ent

    def predict():
        input_data = {}
        try:
            for feature in feature_names:
                if feature == 'BMI':
                    h = entries['Height_cm'].get()
                    w = entries['Weight_kg'].get()
                    if not h.strip() or not w.strip(): raise ValueError("Missing Height or Weight")
                    h_m = float(h) / 100
                    bmi = float(w) / (h_m * h_m)
                    input_data['BMI'] = [bmi]
                elif feature == 'Age':
                    age_str = entries['Age_years'].get()
                    if not age_str.strip(): raise ValueError("Missing Age")
                    input_data['Age'] = [get_age_category(int(age_str))]
                elif feature == 'Sex':
                    input_data['Sex'] = [1.0 if entries['Sex'].get() == "M" else 0.0]
                elif feature in BINARY_FEATURES:
                    input_data[feature] = [1.0 if entries[feature].get() == "Yes" else 0.0]
                else:
                    val = entries[feature].get()
                    if not val.strip(): raise ValueError(f"Missing value for {feature}")
                    input_data[feature] = [float(val)]
                
            df = pd.DataFrame(input_data)
            prob = model.predict_proba(df)[0][1] 
            percentage = prob * 100
            
            show_result_window(percentage)
            
        except ValueError as ve:
            messagebox.showerror("Input Error", f"Please check your inputs.\n{ve}")
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))

    btn_run = tk.Button(root, text="Calculate Risk Percentage", command=predict, font=("Segoe UI", 12, "bold"), bg="#2980B9", fg="white", activebackground="#3498DB", activeforeground="white", relief=tk.FLAT, pady=8, cursor="hand2")
    btn_run.pack(pady=20, fill=tk.X, padx=150)

    root.mainloop()

if __name__ == "__main__":
    main()
