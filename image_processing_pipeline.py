import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

def load_image(image_path):
    """Memuat gambar dari path yang diberikan"""
    if not os.path.exists(image_path):
        print(f"Error: File {image_path} tidak ditemukan!")
        return None
    return cv2.imread(image_path)

def convert_to_grayscale_bitplane(image):
    """
    Konversi RGB ke Grayscale murni dengan memanipulasi bitplanes
    Menggunakan metode luminosity: Y = 0.299R + 0.587G + 0.114B
    """
    if len(image.shape) == 3:
        # Konversi BGR ke RGB terlebih dahulu
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Ekstrak channel
        R = rgb_image[:, :, 0].astype(np.float32)
        G = rgb_image[:, :, 1].astype(np.float32)
        B = rgb_image[:, :, 2].astype(np.float32)
        
        # Hitung grayscale dengan rumus luminosity
        grayscale = (0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)
        
        return grayscale
    return image

def split_rgb_channels(image):
    """Memisahkan gambar ke dalam tiga channel independen (R, G, B)"""
    # Konversi BGR ke RGB untuk visualisasi yang benar
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Ekstrak channel
    R = rgb_image[:, :, 0]
    G = rgb_image[:, :, 1]
    B = rgb_image[:, :, 2]
    
    # Buat gambar untuk setiap channel
    red_channel = np.zeros_like(rgb_image)
    green_channel = np.zeros_like(rgb_image)
    blue_channel = np.zeros_like(rgb_image)
    
    red_channel[:, :, 0] = R
    green_channel[:, :, 1] = G
    blue_channel[:, :, 2] = B
    
    return red_channel, green_channel, blue_channel, R, G, B

def compress_jpeg(image, quality_factor):
    """
    Kompresi gambar dengan quality factor tertentu
    quality_factor: 10 (low), 50 (medium), 90 (high)
    """
    # Encode ke JPEG dengan quality tertentu
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality_factor]
    result, encimg = cv2.imencode('.jpg', image, encode_param)
    
    # Decode kembali untuk ditampilkan
    decoded_img = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
    
    # Dapatkan ukuran file
    file_size_bytes = len(encimg)
    
    return decoded_img, file_size_bytes

def calculate_raw_size(image):
    """Menghitung ukuran raw matematis dari gambar"""
    height, width = image.shape[:2]
    channels = 3 if len(image.shape) == 3 else 1
    
    # Raw size: width * height * channels * 8 bits (1 byte per channel)
    raw_size_bytes = width * height * channels
    
    return raw_size_bytes

def visualize_results(original, grayscale, red_ch, green_ch, blue_ch, 
                      compressed_q10, compressed_q50, compressed_q90,
                      sizes_info):
    """Menampilkan hasil visualisasi dalam satu figure"""
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    
    # Original Image
    axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f'Original Image\n{sizes_info["original_shape"]}')
    axes[0, 0].axis('off')
    
    # Grayscale
    axes[0, 1].imshow(grayscale, cmap='gray')
    axes[0, 1].set_title(f'Grayscale (Luminosity Method)\nSize: {grayscale.shape}')
    axes[0, 1].axis('off')
    
    # Red Channel
    axes[0, 2].imshow(red_ch)
    axes[0, 2].set_title('Red Channel')
    axes[0, 2].axis('off')
    
    # Green Channel
    axes[1, 0].imshow(green_ch)
    axes[1, 0].set_title('Green Channel')
    axes[1, 0].axis('off')
    
    # Blue Channel
    axes[1, 1].imshow(blue_ch)
    axes[1, 1].set_title('Blue Channel')
    axes[1, 1].axis('off')
    
    # Compressed Q=10
    axes[1, 2].imshow(cv2.cvtColor(compressed_q10, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title(f'JPEG Q=10\nSize: {sizes_info["q10_size"]/1024:.2f} KB\n({sizes_info["q10_ratio"]:.1f}% of raw)')
    axes[1, 2].axis('off')
    
    # Compressed Q=50
    axes[2, 0].imshow(cv2.cvtColor(compressed_q50, cv2.COLOR_BGR2RGB))
    axes[2, 0].set_title(f'JPEG Q=50\nSize: {sizes_info["q50_size"]/1024:.2f} KB\n({sizes_info["q50_ratio"]:.1f}% of raw)')
    axes[2, 0].axis('off')
    
    # Compressed Q=90
    axes[2, 1].imshow(cv2.cvtColor(compressed_q90, cv2.COLOR_BGR2RGB))
    axes[2, 1].set_title(f'JPEG Q=90\nSize: {sizes_info["q90_size"]/1024:.2f} KB\n({sizes_info["q90_ratio"]:.1f}% of raw)')
    axes[2, 1].axis('off')
    
    # Comparison plot
    axes[2, 2].bar(['Q=10', 'Q=50', 'Q=90'], 
                   [sizes_info["q10_ratio"], sizes_info["q50_ratio"], sizes_info["q90_ratio"]],
                   color=['red', 'orange', 'green'])
    axes[2, 2].set_ylabel('Percentage of Raw Size (%)')
    axes[2, 2].set_title('Compression Efficiency')
    axes[2, 2].axhline(y=100, color='black', linestyle='--', label='Raw Size (100%)')
    axes[2, 2].legend()
    axes[2, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def generate_markdown_report(sizes_info, output_dir="output"):
    """Menghasilkan laporan Markdown"""
    
    report = (
        f"# Laporan Analisis Kompresi Gambar\n\n"
        f"## Ringkasan Eksekutif\n\n"
        f"Laporan ini menyajikan hasil analisis image processing pipeline yang meliputi:\n"
        f"1. Konversi RGB ke Grayscale menggunakan metode bitplane manipulation\n"
        f"2. Pemisahan channel warna (R, G, B)\n"
        f"3. Kompresi JPEG dengan berbagai quality factor (Q=10, 50, 90)\n\n"
        f"## Spesifikasi Gambar\n\n"
        f"| Parameter | Nilai |\n"
        f"|-----------|-------|\n"
        f"| Dimensi | {sizes_info['dimensions'][0]} x {sizes_info['dimensions'][1]} piksel |\n"
        f"| Total Piksel | {sizes_info['dimensions'][0] * sizes_info['dimensions'][1]:,} piksel |\n"
        f"| Channel (Original) | 3 (RGB) |\n"
        f"| Raw Size (Matematis) | {sizes_info['raw_size'] / 1024:.2f} KB |\n\n"
        f"## Analisis Kompresi JPEG\n\n"
        f"### Perbandingan Ukuran File\n\n"
        f"| Quality Factor | Ukuran File | Persentase dari Raw Size | Efisiensi Kompresi |\n"
        f"|----------------|-------------|--------------------------|--------------------|\n"
        f"| Q = 10 | {sizes_info['q10_size'] / 1024:.2f} KB | {sizes_info['q10_ratio']:.2f}% | Sangat Tinggi |\n"
        f"| Q = 50 | {sizes_info['q50_size'] / 1024:.2f} KB | {sizes_info['q50_ratio']:.2f}% | Sedang |\n"
        f"| Q = 90 | {sizes_info['q90_size'] / 1024:.2f} KB | {sizes_info['q90_ratio']:.2f}% | Rendah |\n\n"
        f"### Kalkulasi Efisiensi\n\n"
        f"#### Rumus yang Digunakan:\n"
        f"```\n"
        f"Raw Size (bytes) = Width × Height × Channels\n"
        f"Ukuran Kompresi (bytes) = Hasil encoding JPEG\n"
        f"Efisiensi (%) = (Ukuran Kompresi / Raw Size) × 100%\n"
        f"```\n\n"
        f"#### Perhitungan Detail:\n\n"
        f"**Raw Size:**\n"
        f"```\n"
        f"{sizes_info['dimensions'][0]} × {sizes_info['dimensions'][1]} × 3 = {sizes_info['raw_size']:,} bytes = {sizes_info['raw_size'] / 1024:.2f} KB\n"
        f"```\n\n"
        f"**Q = 10:**\n"
        f"```\n"
        f"{sizes_info['q10_size']:,} bytes / {sizes_info['raw_size']:,} bytes × 100% = {sizes_info['q10_ratio']:.2f}%\n"
        f"```\n"
        f"Penghematan ruang: **{100 - sizes_info['q10_ratio']:.2f}%**\n\n"
        f"**Q = 50:**\n"
        f"```\n"
        f"{sizes_info['q50_size']:,} bytes / {sizes_info['raw_size']:,} bytes × 100% = {sizes_info['q50_ratio']:.2f}%\n"
        f"```\n"
        f"Penghematan ruang: **{100 - sizes_info['q50_ratio']:.2f}%**\n\n"
        f"**Q = 90:**\n"
        f"```\n"
        f"{sizes_info['q90_size']:,} bytes / {sizes_info['raw_size']:,} bytes × 100% = {sizes_info['q90_ratio']:.2f}%\n"
        f"```\n"
        f"Penghematan ruang: **{100 - sizes_info['q90_ratio']:.2f}%**\n\n"
        f"## Analisis Kualitas vs Ukuran\n\n"
        f"### Trade-off Quality-Size\n\n"
        f"| Quality Factor | Kualitas Visual | Ukuran File | Use Case |\n"
        f"|----------------|----------------|-------------|----------|\n"
        f"| 10 | Rendah (artefak kompresi jelas) | Sangat Kecil | Thumbnail, preview cepat |\n"
        f"| 50 | Sedang (artefak mulai terlihat) | Medium | Web, email, sharing umum |\n"
        f"| 90 | Tinggi (hampir lossless) | Besar | Arsip, editing lanjutan |\n\n"
        f"## Kesimpulan\n\n"
        f"1. **Konversi Grayscale**: Berhasil mengkonversi gambar RGB ke grayscale dengan metode luminosity, mengurangi dimensi data dari 3 channel menjadi 1 channel.\n\n"
        f"2. **Kompresi JPEG**: \n"
        f"   - Q=10 menghasilkan kompresi paling efisien dengan penghematan hingga **{100 - sizes_info['q10_ratio']:.1f}%** ruang penyimpanan\n"
        f"   - Q=90 memberikan kualitas terbaik dengan penghematan **{100 - sizes_info['q90_ratio']:.1f}%**\n"
        f"   - Terdapat trade-off langsung antara kualitas gambar dan ukuran file\n\n"
        f"3. **Rekomendasi**:\n"
        f"   - Gunakan Q=90 untuk gambar yang memerlukan kualitas tinggi\n"
        f"   - Gunakan Q=50 untuk penggunaan web umum\n"
        f"   - Gunakan Q=10 untuk aplikasi yang memprioritaskan kecepatan loading\n\n"
        f"---\n"
        f"**Dibuat oleh:** Mahasiswa  \n"
        f"**Tanggal:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n"
        f"**Tools:** Python 3.x, OpenCV, Pillow, Matplotlib\n"
    )
    
    # Simpan laporan
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "compression_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    
    return report_path

def create_sample_image():
    """Membuat gambar sample untuk demonstrasi jika tidak ada gambar yang diberikan"""
    image = np.ones((512, 512, 3), dtype=np.uint8) * 255
    # Gambar lingkaran dan persegi untuk visualisasi
    cv2.rectangle(image, (100, 100), (200, 200), (0, 0, 255), -1)  # Red
    cv2.rectangle(image, (250, 100), (350, 200), (0, 255, 0), -1)  # Green
    cv2.rectangle(image, (400, 100), (500, 200), (255, 0, 0), -1)  # Blue
    cv2.circle(image, (256, 350), 80, (255, 255, 0), -1)  # Cyan
    return image

def main(image_path="sample_image.jpg", output_dir="output"):
    """Fungsi utama pipeline"""
    
    print("=" * 60)
    print("Image Processing Pipeline - Tugas Praktikum Mandiri")
    print("=" * 60)
    
    # 1. Load image
    print("\n[1/6] Loading image...")
    image = load_image(image_path)
    if image is None:
        print("Membuat sample image untuk demonstrasi...")
        image = create_sample_image()
    
    print(f"Image shape: {image.shape}")
    
    # 2. Konversi ke Grayscale
    print("\n[2/6] Converting to Grayscale using bitplane manipulation...")
    grayscale = convert_to_grayscale_bitplane(image)
    print(f"Grayscale shape: {grayscale.shape}")
    
    # 3. Split RGB channels
    print("\n[3/6] Splitting RGB channels...")
    red_ch, green_ch, blue_ch, R, G, B = split_rgb_channels(image)
    
    # 4. Kompresi JPEG dengan berbagai quality
    print("\n[4/6] Compressing with JPEG...")
    compressed_q10, size_q10 = compress_jpeg(image, 10)
    compressed_q50, size_q50 = compress_jpeg(image, 50)
    compressed_q90, size_q90 = compress_jpeg(image, 90)
    print(f"Q=10: {size_q10/1024:.2f} KB")
    print(f"Q=50: {size_q50/1024:.2f} KB")
    print(f"Q=90: {size_q90/1024:.2f} KB")
    
    # 5. Kalkulasi raw size
    print("\n[5/6] Calculating raw size...")
    raw_size = calculate_raw_size(image)
    print(f"Raw size (mathematical): {raw_size/1024:.2f} KB")
    
    # Hitung persentase
    ratio_q10 = (size_q10 / raw_size) * 100
    ratio_q50 = (size_q50 / raw_size) * 100
    ratio_q90 = (size_q90 / raw_size) * 100
    
    print(f"\nCompression ratios:")
    print(f"  Q=10: {ratio_q10:.1f}% of raw size (saving: {100-ratio_q10:.1f}%)")
    print(f"  Q=50: {ratio_q50:.1f}% of raw size (saving: {100-ratio_q50:.1f}%)")
    print(f"  Q=90: {ratio_q90:.1f}% of raw size (saving: {100-ratio_q90:.1f}%)")
    
    # Siapkan info untuk report
    sizes_info = {
        "dimensions": (image.shape[1], image.shape[0]),
        "raw_size": raw_size,
        "q10_size": size_q10,
        "q50_size": size_q50,
        "q90_size": size_q90,
        "q10_ratio": ratio_q10,
        "q50_ratio": ratio_q50,
        "q90_ratio": ratio_q90,
        "original_shape": f"{image.shape[1]}x{image.shape[0]}"
    }
    
    # 6. Visualisasi dan laporan
    print("\n[6/6] Generating visualizations and report...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Simpan hasil
    cv2.imwrite(os.path.join(output_dir, "grayscale.jpg"), grayscale)
    cv2.imwrite(os.path.join(output_dir, "red_channel.jpg"), red_ch)
    cv2.imwrite(os.path.join(output_dir, "green_channel.jpg"), green_ch)
    cv2.imwrite(os.path.join(output_dir, "blue_channel.jpg"), blue_ch)
    cv2.imwrite(os.path.join(output_dir, "compressed_q10.jpg"), compressed_q10)
    cv2.imwrite(os.path.join(output_dir, "compressed_q50.jpg"), compressed_q50)
    cv2.imwrite(os.path.join(output_dir, "compressed_q90.jpg"), compressed_q90)
    
    # Visualisasi
    fig = visualize_results(image, grayscale, red_ch, green_ch, blue_ch,
                           compressed_q10, compressed_q50, compressed_q90, sizes_info)
    fig.savefig(os.path.join(output_dir, "analysis_results.png"), dpi=150, bbox_inches='tight')
    plt.show()
    
    # Generate report
    report_path = generate_markdown_report(sizes_info, output_dir)
    
    print("\n" + "=" * 60)
    print("PROSES SELESAI!")
    print(f"Output directory: {output_dir}")
    print(f"Laporan Markdown: {report_path}")
    print(f"Visualisasi: {os.path.join(output_dir, 'analysis_results.png')}")
    print("=" * 60)
    
    return sizes_info

# Menjalankan program
if __name__ == "__main__":
    # Ganti dengan path gambar Anda atau biarkan membuat sample
    main(image_path="sample_image.jpg", output_dir="output")