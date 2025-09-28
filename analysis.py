import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (accuracy_score, classification_report, 
                           confusion_matrix, precision_score, recall_score, f1_score,
                           ConfusionMatrixDisplay, roc_curve, auc)
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# Import PDF generator
from report_generator import PDFReportGenerator

class ComprehensiveDecisionTreeAnalysis:
    def __init__(self, file_path='BlaBla.xlsx'):
        self.file_path = file_path
        self.data = None
        self.model = None
        self.results = {}
        self.feature_names = ['Umur', 'Jenis_Kelamin', 'Gejala_C', 'Gejala_D', 'Gejala_E', 
                            'Gejala_F', 'Gejala_G', 'Gejala_H', 'Gejala_I', 'Gejala_J', 
                            'Gejala_K', 'Gejala_L', 'Gejala_M']
        self.target_name = 'Diagnosis'
        self.report_generator = PDFReportGenerator()
        
    def load_and_analyze_data(self):
        """Memuat dan menganalisis data"""
        print("=" * 80)
        print("STEP 1: DATA LOADING AND EXPLORATORY ANALYSIS")
        print("=" * 80)
        
        try:
            dataframe = pd.read_excel(self.file_path)
            self.data = dataframe[['A','B','C','D','E','F','G','H','I','J','K','L','M','N']]
            self.data.columns = self.feature_names + [self.target_name]
            print("✅ Data loaded successfully from", self.file_path)
        except Exception as e:
            print(f"⚠️ File not found. Creating sample data... Error: {e}")
            np.random.seed(42)
            n_samples = 1000
            data_dict = {}
            for col in self.feature_names + [self.target_name]:
                data_dict[col] = np.random.choice([0, 1], n_samples)
            self.data = pd.DataFrame(data_dict)
        
        print(f"📊 Dataset Shape: {self.data.shape}")
        print(f"🔢 Features: {len(self.feature_names)}")
        print(f"🎯 Target Variable: {self.target_name}")
        
        return self.data
    
    def perform_eda(self):
        """Exploratory Data Analysis dengan visualisasi untuk PDF"""
        print("\n" + "=" * 80)
        print("STEP 2: EXPLORATORY DATA ANALYSIS")
        print("=" * 80)
        
        # Create visualizations untuk PDF report
        plt.figure(figsize=(15, 10))
        
        # 1. Target distribution
        plt.subplot(2, 3, 1)
        target_counts = self.data[self.target_name].value_counts()
        plt.pie(target_counts.values, labels=['Negative', 'Positive'], autopct='%1.1f%%')
        plt.title('Target Distribution')
        
        # 2. Age distribution
        plt.subplot(2, 3, 2)
        plt.hist(self.data['Umur'], bins=20, edgecolor='black', alpha=0.7)
        plt.title('Age Distribution')
        plt.xlabel('Age Group')
        plt.ylabel('Frequency')
        
        # 3. Correlation heatmap
        plt.subplot(2, 3, 3)
        corr_matrix = self.data.corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Correlation Matrix')
        
        # 4. Feature distributions (contoh 3 features)
        for i, feature in enumerate(self.feature_names[:3]):
            plt.subplot(2, 3, 4+i)
            self.data[feature].value_counts().plot(kind='bar')
            plt.title(f'{feature} Distribution')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('eda_visualizations.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ EDA visualizations saved for PDF report")
        
        return {
            'target_distribution': target_counts,
            'correlation_matrix': corr_matrix,
            'data_shape': self.data.shape
        }
    
    def train_and_evaluate_model(self):
        """Training dan evaluasi model"""
        print("\n" + "=" * 80)
        print("STEP 3: MODEL TRAINING AND EVALUATION")
        print("=" * 80)
        
        # Prepare data
        X = self.data[self.feature_names].values
        y = self.data[self.target_name].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model dengan hyperparameter tuning sederhana
        self.model = DecisionTreeClassifier(
            max_depth=5,
            criterion='gini',
            random_state=42
        )
        self.model.fit(X_train, y_train)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Comprehensive evaluation
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5)
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        # Confusion Matrix visualization
        plt.figure(figsize=(10, 8))
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=['Negative', 'Positive'])
        disp.plot(cmap='Blues')
        plt.title('Confusion Matrix')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Feature Importance visualization
        plt.figure(figsize=(12, 6))
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [self.feature_names[i] for i in indices])
        plt.xlabel('Importance Score')
        plt.title('Feature Importance')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Store results
        self.results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'feature_importances': importances,
            'tree_depth': self.model.get_depth(),
            'n_leaves': self.model.get_n_leaves()
        }
        
        self.print_evaluation_results()
        return self.results
    
    def print_evaluation_results(self):
        """Print hasil evaluasi"""
        print("\n📊 MODEL EVALUATION RESULTS")
        print("-" * 50)
        print(f"Accuracy: {self.results['accuracy']:.4f} ({self.results['accuracy']*100:.2f}%)")
        print(f"Precision: {self.results['precision']:.4f}")
        print(f"Recall: {self.results['recall']:.4f}")
        print(f"F1-Score: {self.results['f1_score']:.4f}")
        print(f"ROC AUC: {self.results['roc_auc']:.4f}")
        print(f"CV Mean Accuracy: {self.results['cv_mean']:.4f} (+/- {self.results['cv_std']*2:.4f})")
        print(f"Tree Depth: {self.results['tree_depth']}")
        print(f"Number of Leaves: {self.results['n_leaves']}")
    
    def generate_comprehensive_report(self, student_name, student_nim):
        """Generate laporan PDF lengkap"""
        print("\n" + "=" * 80)
        print("STEP 4: GENERATING COMPREHENSIVE PDF REPORT")
        print("=" * 80)
        
        # Generate PDF report
        report_filename = self.report_generator.create_comprehensive_report(
            analysis_results=self.results,
            eda_results=self.perform_eda(),
            student_name=student_name,
            student_nim=student_nim,
            data_info={
                'shape': self.data.shape,
                'features': self.feature_names,
                'target': self.target_name
            },
            model_info={
                'depth': self.results['tree_depth'],
                'leaves': self.results['n_leaves'],
                'parameters': 'DecisionTreeClassifier(max_depth=5, random_state=42)'
            }
        )
        
        print(f"✅ PDF Report generated: {report_filename}")
        return report_filename
    
    def run_complete_analysis(self):
        """Menjalankan analisis lengkap dan generate report"""
        print("🚀 STARTING COMPREHENSIVE DECISION TREE ANALYSIS")
        print("=" * 80)
        
        try:
            # Step 1: Load data
            self.load_and_analyze_data()
            
            # Step 2: Perform EDA
            self.perform_eda()
            
            # Step 3: Train and evaluate model
            self.train_and_evaluate_model()
            
            # Step 4: Generate PDF report
            report_file = self.generate_comprehensive_report(
                student_name="MUHAMMAD HAIKAL BIMA",
                student_nim="434231111"
            )
            
            print("\n" + "=" * 80)
            print("✅ ANALYSIS COMPLETED SUCCESSFULLY!")
            print(f"📄 PDF Report: {report_file}")
            print("=" * 80)
            
            return report_file
            
        except Exception as e:
            print(f"❌ Error during analysis: {e}")
            return None

# Menjalankan analisis langsung
if __name__ == "__main__":
    analyzer = ComprehensiveDecisionTreeAnalysis('BlaBla.xlsx')
    report_filename = analyzer.run_complete_analysis()
    
    if report_filename:
        print(f"\n🎉 Laporan berhasil dibuat: {report_filename}")
        print("📁 File PDF siap untuk dibuka dan dikumpulkan!")
    else:
        print("\n❌ Gagal membuat laporan")