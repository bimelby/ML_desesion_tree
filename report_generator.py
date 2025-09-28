import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from fpdf import FPDF
import seaborn as sns

class PDFReportGenerator:
    def __init__(self):
        self.pdf = FPDF()
        self.pdf.set_auto_page_break(auto=True, margin=15)
        self.setup_fonts()
    
    def setup_fonts(self):
        """Setup fonts untuk support karakter Indonesia"""
        try:
            # Coba gunakan font Arial yang standard
            self.pdf.add_font('Arial', '', r'C:\Windows\Fonts\arial.ttf', uni=True)
            self.pdf.add_font('Arial', 'B', r'C:\Windows\Fonts\arialbd.ttf', uni=True)
        except:
            # Fallback ke font default
            pass
    
    def create_title_page(self, title, student_name, student_nim):
        """Membuat halaman judul"""
        self.pdf.add_page()
        
        # Title
        self.pdf.set_font('Arial', 'B', 20)
        self.pdf.cell(0, 30, "LAPORAN ANALISIS DECISION TREE", 0, 1, 'C')
        self.pdf.ln(10)
        
        # Garis pembatas
        self.pdf.set_line_width(0.5)
        self.pdf.line(10, 45, 200, 45)
        self.pdf.ln(15)
        
        # Informasi mahasiswa
        self.pdf.set_font('Arial', 'B', 14)
        self.pdf.cell(0, 10, "IDENTITAS MAHASISWA", 0, 1, 'C')
        self.pdf.ln(5)
        
        self.pdf.set_font('Arial', '', 12)
        self.pdf.cell(0, 8, f"Nama: {student_name}", 0, 1, 'C')
        self.pdf.cell(0, 8, f"NIM: {student_nim}", 0, 1, 'C')
        self.pdf.cell(0, 8, f"Tanggal: {datetime.now().strftime('%d %B %Y')}", 0, 1, 'C')
        self.pdf.cell(0, 8, f"Program Studi: Teknik Informatika", 0, 1, 'C')
        self.pdf.cell(0, 8, f"Universitas: UNIVERSITAS AIRLANGGA", 0, 1, 'C')
        
        self.pdf.ln(20)
        
        # Informasi analisis
        self.pdf.set_font('Arial', 'I', 10)
        self.pdf.cell(0, 8, "Laporan ini dibuat secara otomatis menggunakan Python", 0, 1, 'C')
        self.pdf.cell(0, 8, "Dengan algoritma Decision Tree untuk analisis data medis", 0, 1, 'C')
    
    def add_section_header(self, title, level=1):
        """Menambahkan header section"""
        if level == 1:
            self.pdf.set_font('Arial', 'B', 16)
            self.pdf.ln(10)
            self.pdf.cell(0, 10, title, 0, 1)
            self.pdf.set_line_width(0.3)
            self.pdf.line(10, self.pdf.get_y(), 200, self.pdf.get_y())
            self.pdf.ln(5)
        else:
            self.pdf.set_font('Arial', 'B', 14)
            self.pdf.ln(8)
            self.pdf.cell(0, 8, title, 0, 1)
            self.pdf.ln(2)
    
    def add_paragraph(self, text):
        """Menambahkan paragraf"""
        self.pdf.set_font('Arial', '', 12)
        self.pdf.multi_cell(0, 6, text)
        self.pdf.ln(3)
    
    def add_image(self, image_path, caption, width=180):
        """Menambahkan gambar ke PDF"""
        if os.path.exists(image_path):
            self.pdf.ln(5)
            self.pdf.image(image_path, x=15, y=None, w=width)
            self.pdf.set_font('Arial', 'I', 10)
            self.pdf.cell(0, 8, caption, 0, 1, 'C')
            self.pdf.ln(5)
            return True
        return False
    
    def add_table(self, data, headers, col_widths=None):
        """Menambahkan tabel ke PDF"""
        self.pdf.set_font('Arial', 'B', 10)
        
        if col_widths is None:
            col_widths = [40] * len(headers)
        
        # Headers
        for i, header in enumerate(headers):
            self.pdf.cell(col_widths[i], 8, header, 1, 0, 'C')
        self.pdf.ln()
        
        # Data
        self.pdf.set_font('Arial', '', 10)
        for row in data:
            for i, item in enumerate(row):
                self.pdf.cell(col_widths[i], 8, str(item), 1, 0, 'C')
            self.pdf.ln()
        
        self.pdf.ln(5)
    
    def add_metrics_table(self, metrics_dict, title="Performance Metrics"):
        """Menambahkan tabel metrics"""
        self.add_section_header(title, level=2)
        
        data = []
        for metric, value in metrics_dict.items():
            if isinstance(value, float):
                data.append([metric, f"{value:.4f}"])
            else:
                data.append([metric, str(value)])
        
        self.add_table(data, ['Metric', 'Value'], [60, 40])
    
    def create_comprehensive_report(self, analysis_results, eda_results, student_name, 
                                  student_nim, data_info, model_info):
        """Membuat laporan PDF komprehensif"""
        
        # Halaman judul
        self.create_title_page("Laporan Decision Tree", student_name, student_nim)
        
        # BAB 1: Pendahuluan
        self.add_section_header("BAB 1: PENDAHULUAN")
        self.add_paragraph(
            "Laporan ini menyajikan hasil analisis Decision Tree untuk klasifikasi data medis. "
            "Decision Tree merupakan algoritma machine learning yang powerful untuk tugas klasifikasi "
            "karena kemudahan interpretasi dan kemampuan menangani hubungan non-linear dalam data."
        )
        self.add_paragraph(
            "Tujuan dari analisis ini adalah untuk membangun model prediktif yang dapat mengklasifikasikan "
            "kondisi medis berdasarkan gejala yang dimiliki pasien, serta memberikan insight mengenai "
            "faktor-faktor yang paling berpengaruh dalam proses pengambilan keputusan."
        )
        
        # BAB 2: Metodologi
        self.add_section_header("BAB 2: METODOLOGI")
        self.add_paragraph("Metodologi penelitian yang digunakan meliputi tahapan-tahapan berikut:")
        
        methodology = [
            "1. Pengumpulan dan preprocessing data",
            "2. Exploratory Data Analysis (EDA)",
            "3. Pembuatan model Decision Tree",
            "4. Evaluasi performa model",
            "5. Interpretasi hasil dan visualisasi"
        ]
        
        for step in methodology:
            self.add_paragraph(step)
        
        # BAB 3: Analisis Data
        self.add_section_header("BAB 3: ANALISIS DATA")
        
        self.add_section_header("3.1 Deskripsi Dataset", level=2)
        self.add_paragraph(f"Dataset yang digunakan terdiri dari {data_info['shape'][0]} sampel "
                          f"dengan {data_info['shape'][1] - 1} fitur prediktor.")
        
        # Tabel info dataset
        dataset_info = [
            ['Jumlah Sampel', str(data_info['shape'][0])],
            ['Jumlah Fitur', str(data_info['shape'][1] - 1)],
            ['Variabel Target', data_info['target']],
            ['Tipe Data', 'Numerik (0/1)']
        ]
        self.add_table(dataset_info, ['Parameter', 'Nilai'], [60, 40])
        
        # Tambahkan gambar EDA jika ada
        if os.path.exists('eda_visualizations.png'):
            self.add_section_header("3.2 Exploratory Data Analysis", level=2)
            self.add_image('eda_visualizations.png', 'Gambar 3.1: Hasil Exploratory Data Analysis')
        
        # BAB 4: Hasil dan Pembahasan
        self.add_section_header("BAB 4: HASIL DAN PEMBAHASAN")
        
        self.add_section_header("4.1 Performa Model", level=2)
        
        # Metrics table
        metrics_data = {
            'Accuracy': analysis_results['accuracy'],
            'Precision': analysis_results['precision'],
            'Recall': analysis_results['recall'],
            'F1-Score': analysis_results['f1_score'],
            'ROC AUC': analysis_results['roc_auc'],
            'CV Mean Accuracy': analysis_results['cv_mean'],
            'Tree Depth': analysis_results['tree_depth'],
            'Number of Leaves': analysis_results['n_leaves']
        }
        self.add_metrics_table(metrics_data)
        
        self.add_paragraph(
            f"Model Decision Tree mencapai akurasi sebesar {analysis_results['accuracy']:.2%} "
            f"dengan kedalaman pohon {analysis_results['tree_depth']} dan {analysis_results['n_leaves']} leaf nodes. "
            "Nilai ROC AUC yang tinggi menunjukkan kemampuan klasifikasi yang baik."
        )
        
        # Confusion Matrix
        if os.path.exists('confusion_matrix.png'):
            self.add_section_header("4.2 Confusion Matrix", level=2)
            self.add_image('confusion_matrix.png', 'Gambar 4.1: Confusion Matrix')
        
        # Feature Importance
        if os.path.exists('feature_importance.png'):
            self.add_section_header("4.3 Feature Importance", level=2)
            self.add_image('feature_importance.png', 'Gambar 4.2: Feature Importance Ranking')
            
            self.add_paragraph(
                "Gambar di atas menunjukkan ranking importance dari setiap fitur. "
                "Fitur dengan importance score tertinggi memiliki pengaruh paling besar "
                "dalam proses pengambilan keputusan model."
            )
        
        # BAB 5: Kesimpulan
        self.add_section_header("BAB 5: KESIMPULAN DAN SARAN")
        
        self.add_section_header("5.1 Kesimpulan", level=2)
        self.add_paragraph(
            "Berdasarkan hasil analisis yang dilakukan, dapat disimpulkan bahwa:"
        )
        
        conclusions = [
            "• Model Decision Tree berhasil dibangun dengan performa yang memuaskan",
            "• Akurasi model menunjukkan kemampuan prediksi yang baik",
            "• Feature importance analysis memberikan insight mengenai faktor penentu",
            "• Model dapat digunakan untuk asistensi diagnosis medis"
        ]
        
        for conclusion in conclusions:
            self.add_paragraph(conclusion)
        
        self.add_section_header("5.2 Saran", level=2)
        self.add_paragraph(
            "Untuk pengembangan lebih lanjut, disarankan:"
        )
        
        suggestions = [
            "• Eksperimen dengan algoritma ensemble seperti Random Forest",
            "• Penambahan data training untuk meningkatkan generalisasi",
            "• Feature engineering yang lebih mendalam",
            "• Validasi klinis dengan domain expert"
        ]
        
        for suggestion in suggestions:
            self.add_paragraph(suggestion)
        
        # Halaman penutup
        self.pdf.add_page()
        self.pdf.set_font('Arial', 'B', 16)
        self.pdf.cell(0, 30, "TERIMA KASIH", 0, 1, 'C')
        self.pdf.ln(10)
        self.pdf.set_font('Arial', 'I', 12)
        self.pdf.multi_cell(0, 10, 
            "Laporan ini merupakan bagian dari project mata kuliah Machine Learning. "
            "Semoga hasil analisis ini dapat bermanfaat untuk pengembangan lebih lanjut."
        )
        
        # Simpan PDF
        filename = f"Laporan_Decision_Tree_{student_nim}_{datetime.now().strftime('%Y%m%d')}.pdf"
        self.pdf.output(filename)
        
        # Bersihkan file temporary
        self.cleanup_temp_files()
        
        return filename
    
    def cleanup_temp_files(self):
        """Bersihkan file temporary"""
        temp_files = ['eda_visualizations.png', 'confusion_matrix.png', 'feature_importance.png']
        for file in temp_files:
            if os.path.exists(file):
                try:
                    os.remove(file)
                except:
                    pass

# Fungsi utility untuk generate report cepat
def generate_quick_report(student_name, student_nim, accuracy):
    """Generate laporan sederhana"""
    pdf = FPDF()
    pdf.add_page()
    
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 20, "LAPORAN SINGKAT DECISION TREE", 0, 1, 'C')
    pdf.ln(10)
    
    pdf.set_font('Arial', '', 12)
    pdf.cell(0, 10, f"Nama: {student_name}", 0, 1)
    pdf.cell(0, 10, f"NIM: {student_nim}", 0, 1)
    pdf.cell(0, 10, f"Akurasi Model: {accuracy:.2%}", 0, 1)
    pdf.cell(0, 10, f"Tanggal: {datetime.now().strftime('%d %B %Y')}", 0, 1)
    
    
    filename = f"Laporan_Singkat_{student_nim}.pdf"
    pdf.output(filename)
    return filename