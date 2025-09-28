import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import time

# ==================================================
# KONFIGURASI HALAMAN
# ==================================================
st.set_page_config(
    page_title="HealthAI - Diagnosis Medis",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CSS MODERN - BACKGROUND PUTIH, TEXT GELAP
# ==================================================
st.markdown("""
<style>
    /* Background putih bersih */
    .stApp {
        background-color: #ffffff;
    }
    
    /* Pastikan semua text gelap */
    .stMarkdown, .stText, .stNumberInput, .stSelectbox, .stRadio {
        color: #1a1a1a !important;
    }
    
    /* Input fields dengan text gelap */
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        color: #1a1a1a !important;
        background-color: white !important;
    }
    
    /* Header utama */
    .main-header {
        font-size: 2.8rem;
        color: #1a73e8;
        text-align: center;
        margin: 1rem 0;
        font-weight: 800;
    }
    
    /* Card metrics */
    .metric-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #1a73e8;
        margin: 0.5rem;
        box-shadow: 0 3px 10px rgba(0,0,0,0.1);
        color: #1a1a1a;
    }
    
    /* Prediction cards */
    .prediction-positive {
        background: #ffebee;
        color: #c62828;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.8rem;
        font-weight: bold;
        margin: 1rem 0;
        border: 2px solid #ffcdd2;
    }
    
    .prediction-negative {
        background: #e8f5e8;
        color: #2e7d32;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.8rem;
        font-weight: bold;
        margin: 1rem 0;
        border: 2px solid #c8e6c9;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.6rem;
        color: #1a73e8;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e3f2fd;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f8f9fa;
    }
    
    /* Metric containers */
    [data-testid="metric-container"] {
        background-color: #f8f9fa;
        color: #1a1a1a;
    }
    
    [data-testid="metric-label"] {
        color: #666 !important;
    }
    
    [data-testid="metric-value"] {
        color: #1a73e8 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==================================================
# KELAS APLIKASI
# ==================================================
class HealthAIApp:
    def __init__(self):
        self.data = None
        self.model = None
        self.feature_names = ['Umur', 'Jenis_Kelamin', 'Gejala_C', 'Gejala_D', 'Gejala_E', 
                            'Gejala_F', 'Gejala_G', 'Gejala_H', 'Gejala_I', 'Gejala_J', 
                            'Gejala_K', 'Gejala_L', 'Gejala_M']
        
    def load_data(self, file):
        """Load data dari file Excel"""
        try:
            df = pd.read_excel(file)
            self.data = df[['A','B','C','D','E','F','G','H','I','J','K','L','M','N']]
            self.data.columns = self.feature_names + ['Diagnosis']
            return True, "✅ Data berhasil dimuat!"
        except Exception as e:
            # Buat data contoh jika file error
            np.random.seed(42)
            n_samples = 800
            data_dict = {}
            for feature in self.feature_names:
                data_dict[feature] = np.random.choice([0, 1], n_samples)
            data_dict['Diagnosis'] = np.random.choice([0, 1], n_samples)
            self.data = pd.DataFrame(data_dict)
            return False, "⚠️ Menggunakan data contoh"
    
    def train_model(self, max_depth=5):
        """Train model Decision Tree"""
        X = self.data[self.feature_names].values
        y = self.data['Diagnosis'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Evaluasi model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        return accuracy, X_test, y_test, y_pred

# ==================================================
# FUNGSI BANTUAN
# ==================================================
def create_metric_card(value, label, icon, color="#1a73e8"):
    """Membuat metric card"""
    st.markdown(f"""
    <div class="metric-card">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <h3 style="margin: 0; font-size: 1.8rem; color: {color}; font-weight: 700;">{value}</h3>
                <p style="margin: 0; color: #666; font-size: 0.9rem;">{label}</p>
            </div>
            <span style="font-size: 2rem; color: {color};">{icon}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==================================================
# APLIKASI UTAMA
# ==================================================
def main():
    # Header
    st.markdown('<div class="main-header">🏥 HealthAI - Sistem Diagnosis Medis</div>', unsafe_allow_html=True)
    
    # Info penulis
    st.markdown("""
    <div style="text-align: center; background: #f8f9fa; padding: 1rem; border-radius: 10px; margin: 1rem 0;">
        <h3 style="margin: 0; color: #1a73e8;">MUHAMMAD HAIKAL BIMA</h3>
        <p style="margin: 0; color: #666;">NIM: 434231111 - Teknik Informatika</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Ikon kesehatan
    st.markdown("""
    <div style="text-align: center; margin: 1rem 0;">
        <span style="font-size: 2.5rem; margin: 0 0.5rem; color: #1a73e8;">🏥</span>
        <span style="font-size: 2.5rem; margin: 0 0.5rem; color: #34a853;">💊</span>
        <span style="font-size: 2.5rem; margin: 0 0.5rem; color: #00bcd4;">🩺</span>
        <span style="font-size: 2.5rem; margin: 0 0.5rem; color: #ff9800;">🧬</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Inisialisasi app
    if 'app' not in st.session_state:
        st.session_state.app = HealthAIApp()
        st.session_state.trained = False
    
    app = st.session_state.app
    
    # Sidebar navigation
    with st.sidebar:
        st.markdown("### 🧭 Menu Navigasi")
        page = st.radio("Pilih Halaman:", 
                       ["📊 Data", "🤖 Training", "🔮 Prediksi", "📈 Hasil"])
        
        st.markdown("---")
        st.markdown("### ℹ️ Status Sistem")
        
        if app.data is not None:
            st.success("✅ Data Terload")
        else:
            st.warning("⏳ Menunggu Data")
        
        if st.session_state.trained:
            st.success("✅ Model Siap")
        else:
            st.warning("⏳ Butuh Training")
    
    # ==================== HALAMAN DATA ====================
    if page == "📊 Data":
        st.markdown('<div class="section-header">📊 Analisis Data</div>', unsafe_allow_html=True)
        
        # File upload
        uploaded_file = st.file_uploader("Unggah file Excel", type=['xlsx'])
        if uploaded_file is not None:
            with st.spinner("Memuat data..."):
                success, message = app.load_data(uploaded_file)
                if success:
                    st.success(message)
                else:
                    st.warning(message)
        
        if app.data is not None:
            # Metrics dashboard
            st.markdown("### 📈 Statistik Data")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                create_metric_card(len(app.data), "Total Sampel", "👥", "#1a73e8")
            with col2:
                create_metric_card(len(app.feature_names), "Jumlah Fitur", "🎯", "#34a853")
            with col3:
                positive = app.data['Diagnosis'].sum()
                create_metric_card(positive, "Kasus Positif", "🟢", "#fbbc05")
            with col4:
                negative = len(app.data) - positive
                create_metric_card(negative, "Kasus Negatif", "🔴", "#ea4335")
            
            # Data preview
            st.markdown("### 📋 Preview Data")
            st.dataframe(app.data.head(10), use_container_width=True)
            
            # Visualizations
            st.markdown("### 📊 Visualisasi Data")
            col1, col2 = st.columns(2)
            
            with col1:
                # Pie chart diagnosis
                fig = px.pie(values=app.data['Diagnosis'].value_counts(), 
                           names=['Sehat', 'Berisiko'],
                           title='Distribusi Diagnosis',
                           color_discrete_sequence=['#34a853', '#ea4335'])
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Histogram usia
                fig = px.histogram(app.data, x='Umur', 
                                 title='Distribusi Usia Pasien',
                                 nbins=15,
                                 color_discrete_sequence=['#1a73e8'])
                st.plotly_chart(fig, use_container_width=True)
    
    # ==================== HALAMAN TRAINING ====================
    elif page == "🤖 Training":
        st.markdown('<div class="section-header">🤖 Training Model AI</div>', unsafe_allow_html=True)
        
        if app.data is None:
            st.error("❌ Silakan load data terlebih dahulu di halaman Data")
            return
        
        # Training parameters
        col1, col2 = st.columns(2)
        with col1:
            max_depth = st.slider("Kedalaman Pohon", 2, 10, 5)
        
        if st.button("🚀 Mulai Training Model", type="primary", use_container_width=True):
            with st.spinner("Training model AI..."):
                # Simulasi loading
                progress_bar = st.progress(0)
                for i in range(100):
                    progress_bar.progress(i + 1)
                    time.sleep(0.01)
                
                accuracy, X_test, y_test, y_pred = app.train_model(max_depth)
                st.session_state.trained = True
                st.session_state.accuracy = accuracy
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.y_pred = y_pred
            
            st.success(f"✅ Training selesai! Akurasi: {accuracy:.2%}")
            
            # Feature importance
            st.markdown("### 🎯 Tingkat Kepentingan Fitur")
            importance_df = pd.DataFrame({
                'Fitur': app.feature_names,
                'Penting': app.model.feature_importances_
            }).sort_values('Penting', ascending=True)
            
            fig = px.bar(importance_df, x='Penting', y='Fitur', 
                        orientation='h',
                        title='Feature Importance',
                        color='Penting',
                        color_continuous_scale='viridis')
            st.plotly_chart(fig, use_container_width=True)
    
    # ==================== HALAMAN PREDIKSI ====================
    elif page == "🔮 Prediksi":
        st.markdown('<div class="section-header">🔮 Prediksi Diagnosis</div>', unsafe_allow_html=True)
        
        if not st.session_state.get('trained', False):
            st.error("❌ Silakan training model terlebih dahulu")
            return
        
        with st.form("prediction_form"):
            st.markdown("### 👤 Data Pasien")
            
            col1, col2 = st.columns(2)
            with col1:
                umur = st.number_input("Usia Pasien", 1, 100, 45)
                jenis_kelamin = st.radio("Jenis Kelamin", [("Perempuan", 0), ("Laki-laki", 1)])[1]
            
            st.markdown("### 🤒 Gejala Klinis")
            st.caption("Pilih 1 untuk Ya, 0 untuk Tidak")
            
            gejala_values = []
            cols = st.columns(4)
            for i, gejala in enumerate(app.feature_names[2:]):  # Skip umur dan jenis kelamin
                with cols[i % 4]:
                    gejala_values.append(st.selectbox(gejala, [0, 1], key=gejala))
            
            if st.form_submit_button("🔍 Diagnosis Sekarang", type="primary", use_container_width=True):
                # Prepare input data
                input_data = np.array([[umur, jenis_kelamin] + gejala_values])
                
                # Predict
                prediction = app.model.predict(input_data)[0]
                probability = app.model.predict_proba(input_data)[0]
                
                # Display results
                if prediction == 1:
                    st.markdown('<div class="prediction-positive">🔴 DIAGNOSIS: POSITIF</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="prediction-negative">🟢 DIAGNOSIS: NEGATIF</div>', unsafe_allow_html=True)
                
                # Probability chart
                st.markdown("### 📊 Tingkat Keyakinan AI")
                prob_df = pd.DataFrame({
                    'Diagnosis': ['Negatif', 'Positif'],
                    'Probabilitas': probability
                })
                
                fig = px.bar(prob_df, x='Diagnosis', y='Probabilitas',
                           title='Probabilitas Diagnosis',
                           color='Probabilitas',
                           color_continuous_scale=['#34a853', '#ea4335'])
                fig.update_layout(yaxis_tickformat='.2%')
                st.plotly_chart(fig, use_container_width=True)
                
                # Probability metrics
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Probabilitas Negatif", f"{probability[0]:.2%}")
                with col2:
                    st.metric("Probabilitas Positif", f"{probability[1]:.2%}")
    
    # ==================== HALAMAN HASIL ====================
    else:
        st.markdown('<div class="section-header">📈 Hasil dan Evaluasi</div>', unsafe_allow_html=True)
        
        if not st.session_state.get('trained', False):
            st.error("❌ Belum ada model yang ditraining")
            return
        
        # Performance metrics
        accuracy = st.session_state.accuracy
        
        st.markdown("### 🎯 Performa Model")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Akurasi", f"{accuracy:.2%}")
        with col2:
            st.metric("Kedalaman Pohon", app.model.get_depth())
        with col3:
            st.metric("Jumlah Daun", app.model.get_n_leaves())
        with col4:
            st.metric("Jumlah Fitur", len(app.feature_names))
        
        # Confusion Matrix
        st.markdown("### 📋 Confusion Matrix")
        cm = confusion_matrix(st.session_state.y_test, st.session_state.y_pred)
        fig = px.imshow(cm, 
                       labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                       x=['Negatif', 'Positif'],
                       y=['Negatif', 'Positif'],
                       text_auto=True,
                       color_continuous_scale='Blues')
        st.plotly_chart(fig, use_container_width=True)
        
        # Decision Tree Visualization
        st.markdown("### 🌳 Visualisasi Pohon Keputusan")
        max_depth_viz = st.slider("Tampilkan hingga kedalaman:", 2, 5, 3, key="tree_viz")
        
        fig, ax = plt.subplots(figsize=(12, 8))
        plot_tree(app.model, 
                 feature_names=app.feature_names,
                 class_names=['Negatif', 'Positif'],
                 filled=True,
                 rounded=True,
                 max_depth=max_depth_viz,
                 ax=ax,
                 fontsize=10)
        plt.title('Struktur Decision Tree', fontsize=14, fontweight='bold')
        st.pyplot(fig)

# Jalankan aplikasi
if __name__ == "__main__":
    main()