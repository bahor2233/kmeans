import sys
import numpy as np
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from sklearn.cluster import KMeans
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QSpinBox, 
                             QTableWidget, QTableWidgetItem, QTabWidget, QFrame, QLineEdit, QMessageBox)
from PyQt6.QtGui import QFont
from PyQt6.QtCore import Qt

class DiabetesKMeansApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("K-Means: Qand Miqdori va Diagnostika Tizimi")
        self.resize(1300, 850)
        self.kmeans_model = None  # Modelni saqlash uchun
        self.init_ui()

    def init_ui(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)

        # --- CHAP PANEL ---
        self.side_panel = QVBoxLayout()
        
        # 1. Umumiy Tahlil qismi
        self.side_panel.addWidget(QLabel("<b>1. BAZAVIY TAHLIL</b>"))
        self.k_input = QSpinBox()
        self.k_input.setRange(2, 5)
        self.k_input.setValue(3)
        self.side_panel.addWidget(QLabel("Guruhlar soni:"))
        self.side_panel.addWidget(self.k_input)

        self.train_btn = QPushButton("Modelni O'qitish")
        self.train_btn.setStyleSheet("background-color: #2ecc71; color: white; font-weight: bold; height: 40px;")
        self.train_btn.clicked.connect(self.train_model)
        self.side_panel.addWidget(self.train_btn)

        self.side_panel.addWidget(QFrame()) # Bo'shliq

        # 2. Shaxsiy kiritish qismi (Siz so'ragan bo'lim)
        self.side_panel.addWidget(QLabel("<b>2. SHAXSIY DIAGNOSTIKA</b>"))
        
        self.glucose_input = QLineEdit()
        self.glucose_input.setPlaceholderText("Glyukoza (masalan: 140)")
        self.side_panel.addWidget(QLabel("Glyukoza miqdori:"))
        self.side_panel.addWidget(self.glucose_input)

        self.bmi_input = QLineEdit()
        self.bmi_input.setPlaceholderText("BMI (masalan: 28.5)")
        self.side_panel.addWidget(QLabel("BMI ko'rsatkichi:"))
        self.side_panel.addWidget(self.bmi_input)

        self.predict_btn = QPushButton("Guruhni Aniqlash")
        self.predict_btn.setStyleSheet("background-color: #e74c3c; color: white; font-weight: bold; height: 40px;")
        self.predict_btn.clicked.connect(self.predict_individual)
        self.side_panel.addWidget(self.predict_btn)

        self.side_panel.addStretch()

        # --- O'NG PANEL ---
        self.tabs = QTabWidget()
        self.canvas_container = QWidget()
        self.canvas_layout = QVBoxLayout(self.canvas_container)
        self.figure, self.ax = plt.subplots()
        self.canvas = FigureCanvas(self.figure)
        self.canvas_layout.addWidget(self.canvas)
        
        self.table = QTableWidget()
        self.tabs.addTab(self.canvas_container, "Grafik Tahlil")
        self.tabs.addTab(self.table, "Raqamli Hisobot")

        self.main_layout.addLayout(self.side_panel, 1)
        self.main_layout.addWidget(self.tabs, 4)

    def train_model(self):
        k = self.k_input.value()
        # Tasodifiy tibbiy ma'lumotlar yaratish
        self.X = np.random.rand(400, 2) * [130, 25] + [70, 18]
        
        self.kmeans_model = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        self.y_labels = self.kmeans_model.fit_predict(self.X)
        
        self.update_plot()
        self.update_table()

    def update_plot(self, user_point=None):
        self.ax.clear()
        self.ax.scatter(self.X[:, 0], self.X[:, 1], c=self.y_labels, cmap='viridis', alpha=0.5, marker='^')
        centers = self.kmeans_model.cluster_centers_
        self.ax.scatter(centers[:, 0], centers[:, 1], s=200, c='black', marker='X', label='Sentroidlar')

        if user_point is not None:
            # Foydalanuvchi kiritgan nuqtani grafikda katta qizil nuqta bilan ko'rsatish
            self.ax.scatter(user_point[0], user_point[1], s=300, c='red', edgecolors='white', marker='*', label='SIZ')

        self.ax.set_title("Qand Miqdori va BMI Bo'yicha Guruhlanish")
        self.ax.set_xlabel("Glyukoza (mg/dL)")
        self.ax.set_ylabel("BMI (Vazn indeksi)")
        self.ax.legend()
        self.canvas.draw()

    def update_table(self):
        centers = self.kmeans_model.cluster_centers_
        self.table.setRowCount(len(centers))
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Guruh", "O'rtacha Glyukoza", "O'rtacha BMI"])
        for i, c in enumerate(centers):
            self.table.setItem(i, 0, QTableWidgetItem(f"Guruh {i+1}"))
            self.table.setItem(i, 1, QTableWidgetItem(f"{c[0]:.2f}"))
            self.table.setItem(i, 2, QTableWidgetItem(f"{c[1]:.2f}"))

    def predict_individual(self):
        if self.kmeans_model is None:
            QMessageBox.warning(self, "Xato", "Avval modelni o'qitish tugmasini bosing!")
            return

        try:
            g = float(self.glucose_input.text())
            b = float(self.bmi_input.text())
            
            user_data = np.array([[g, b]])
            cluster_id = self.kmeans_model.predict(user_data)[0]
            
            # Grafikda yangilash
            self.update_plot(user_point=[g, b])
            
            QMessageBox.information(self, "Natija", f"Siz kiritgan ko'rsatkichlar {cluster_id + 1}-guruhga mansub.")
        except ValueError:
            QMessageBox.critical(self, "Xato", "Iltimos, faqat raqamlarni kiriting!")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = DiabetesKMeansApp()
    window.show()
    sys.exit(app.exec())