import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Set TensorFlow environment to avoid warning messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Path for the Excel file
file_path = r"C:\Users\HP\Desktop\ML\Data_RF_2.1.xlsx"

# Check if file exists
if os.path.exists(file_path):
    print("Fail dikenalpasti, meneruskan dengan memuatkan fail.")
    data = pd.read_excel(file_path)
else:
    print("Fail tidak ditemui, sila semak semula lokasi fail.")
    exit()

# Pairplot dengan hue berdasarkan pembolehubah 'Status' dan palet warna 'Set1'
pairplot = sns.pairplot(data, hue='Status', palette='Set1')

# Tambah figura dan paksa penambahan tajuk
fig = pairplot.fig  # Dapatkan objek figura daripada pairplot
fig.subplots_adjust(top=0.92)  # Laraskan ruang di atas plot
fig.suptitle("Graf Plot Pasangan Status Kesihatan Mental", fontsize=16)  # Tambah tajuk

# Memaparkan graf
plt.show()
