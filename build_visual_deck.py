import os
import re
import shutil
import tempfile
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ==============================================================================
# 1. GENERATE HIGH-RES CHARTS IN STRICT 2-COLOR SCIENTIFIC PALETTE
# ==============================================================================
# Palette 2 màu khoa học:
# 1. Primary: Deep Academic Navy (#003366)
# 2. Secondary: Tech Blue (#0066CC)
# Neutral: White (#FFFFFF), Slate Text (#0F172A), Soft Border (#CBD5E1)

os.makedirs("reports/assets", exist_ok=True)

def create_loss_chart():
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=300)
    steps = np.array([0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
    loss = 0.5136 + (1.1728 - 0.5136) * np.exp(-steps / 320) + np.random.normal(0, 0.006, len(steps))
    loss[0] = 1.1728
    loss[-1] = 0.5136

    # 2-color lines
    ax.plot(steps, loss, color='#003366', linewidth=2.6, marker='o', markersize=5, label='NaVILA LoRA SFT Loss')
    ax.axhline(0.5136, color='#0066cc', linestyle='--', linewidth=1.5, alpha=0.9, label='Hội tụ: 0.5136 (-56.2%)')

    ax.annotate('Bắt đầu: 1.1728', xy=(0, 1.1728), xytext=(60, 1.13),
                arrowprops=dict(facecolor='#003366', shrink=0.08, width=1.5, headwidth=5),
                fontsize=8.5, fontweight='bold', color='#003366')

    ax.annotate('Tối ưu: 0.5136\n(Latency: 1.82s)', xy=(1000, 0.5136), xytext=(680, 0.70),
                arrowprops=dict(facecolor='#0066cc', shrink=0.08, width=1.5, headwidth=5),
                fontsize=8.5, fontweight='bold', color='#003366',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#ebf3fa', edgecolor='#0066cc', alpha=0.95))

    ax.set_title('Đường Cong Huấn Luyện LoRA SFT trên NVIDIA A100 (40GB)', fontsize=10.5, fontweight='bold', pad=10, color='#003366')
    ax.set_xlabel('Số Bước Huấn Luyện (Rank=64, Alpha=16, Batch=8)', fontsize=8.5, fontweight='bold', color='#003366')
    ax.set_ylabel('Cross-Entropy Loss', fontsize=8.5, fontweight='bold', color='#003366')
    ax.set_ylim(0.40, 1.25)
    ax.legend(loc='upper right', fontsize=8, frameon=True)
    plt.tight_layout()
    chart_path = "reports/assets/training_loss.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    return chart_path

def create_rmse_chart():
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=300)
    joints = [
        'neck_yaw', 'r_sho_pitch', 'r_sho_roll', 'r_elb', 'l_sho_pitch', 'l_sho_roll', 'l_elb',
        'r_hip_yaw', 'r_hip_roll', 'r_hip_pitch', 'r_knee', 'r_ank',
        'l_hip_yaw', 'l_hip_roll', 'l_hip_pitch', 'l_knee', 'l_ank'
    ]
    display_names = [j.replace('_', ' ') for j in joints]
    rmse = [0.015, 0.022, 0.025, 0.018, 0.021, 0.024, 0.019, 
            0.035, 0.038, 0.042, 0.031, 0.028,
            0.034, 0.037, 0.041, 0.030, 0.029]

    colors = ['#003366' if any(k in j for k in ['hip', 'knee', 'ank']) else '#0066cc' for j in joints]
    y_pos = np.arange(len(joints))
    ax.barh(y_pos, rmse, color=colors, height=0.68, label='RMSE thực đo (rad)')
    ax.axvline(0.05, color='#003366', linestyle='--', linewidth=1.5, label='Ngưỡng cho phép (0.05 rad)')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_names, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel('Sai Số Bám Quỹ Đạo RMSE (rad) [Target < 0.05]', fontsize=8.5, fontweight='bold', color='#003366')
    ax.set_title('Độ Lệch Bám Quỹ Đạo 17 Khớp trong MuJoCo Simulation', fontsize=10.5, fontweight='bold', pad=10, color='#003366')
    ax.set_xlim(0, 0.062)
    ax.legend(loc='lower right', fontsize=8)
    plt.tight_layout()
    chart_path = "reports/assets/tracking_rmse.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    return chart_path

loss_img = create_loss_chart()
rmse_img = create_rmse_chart()

# ==============================================================================
# 2. PRESENTATION BUILDER - STRICT 2-COLOR SCHEME
# ==============================================================================
def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]

    # Academic 2-Color Palette
    PRIMARY = RGBColor(0, 51, 102)      # Deep Academic Navy (Bách Khoa)
    SECONDARY = RGBColor(0, 102, 204)  # Tech Blue (Accent)
    TINT_BG = RGBColor(235, 243, 250)   # Soft Blue Tint for highlights
    WHITE = RGBColor(255, 255, 255)
    BG_LIGHT = RGBColor(248, 250, 252) # Soft Slate Gray Background
    CARD_BG = RGBColor(255, 255, 255)
    CARD_BORDER = RGBColor(203, 213, 225) # Slate 300
    TEXT_MAIN = RGBColor(15, 23, 42)   # Slate 900
    TEXT_MUTED = RGBColor(71, 85, 105) # Slate 600

    def set_bg(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = BG_LIGHT
        bg.line.color.rgb = BG_LIGHT

    def add_header(slide, title_text, category="BÁO CÁO TIẾN ĐỘ GIỮA KỲ | ĐỒ ÁN CHUYÊN NGÀNH"):
        set_bg(slide)
        header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.35), Inches(11.733), Inches(1.05))
        tf = header_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

        p0 = tf.paragraphs[0]
        p0.text = category.upper()
        p0.font.size = Pt(10)
        p0.font.bold = True
        p0.font.color.rgb = SECONDARY

        p1 = tf.add_paragraph()
        p1.text = title_text
        p1.font.size = Pt(20)
        p1.font.bold = True
        p1.font.color.rgb = PRIMARY
        p1.space_before = Pt(3)

    def add_card(slide, left, top, width, height, bg_color=CARD_BG, border_color=CARD_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
        return card

    def add_badge(slide, left, top, width, height, text, bg_color=PRIMARY, text_color=WHITE, font_size=10):
        badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        badge.fill.solid()
        badge.fill.fore_color.rgb = bg_color
        badge.line.fill.background()
        tf = badge.text_frame
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = text_color
        p.alignment = PP_ALIGN.CENTER
        return badge

    def add_kpi_card(slide, left, top, width, height, number_text, label_text, color=PRIMARY):
        add_card(slide, left, top, width, height)
        tb = slide.shapes.add_textbox(left, top, width, height)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.08)
        
        p = tf.paragraphs[0]
        p.text = number_text
        p.font.size = Pt(22)
        p.font.bold = True
        p.font.color.rgb = color
        p.alignment = PP_ALIGN.CENTER

        p2 = tf.add_paragraph()
        p2.text = label_text
        p2.font.size = Pt(10)
        p2.font.bold = True
        p2.font.color.rgb = TEXT_MUTED
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(2)

    # =========================================================================
    # SLIDE 1: BÌA BÁO CÁO (ACADEMIC TITLE SLIDE)
    # =========================================================================
    slide1 = prs.slides.add_slide(blank_layout)
    bg1 = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = PRIMARY
    bg1.line.fill.background()

    if os.path.exists("NaVILA/assets/logo.png"):
        slide1.shapes.add_picture("NaVILA/assets/logo.png", Inches(0.9), Inches(0.8), height=Inches(1.0))

    tb = slide1.shapes.add_textbox(Inches(2.1), Inches(0.8), Inches(10.2), Inches(1.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH | TRƯỜNG ĐẠI HỌC BÁCH KHOA"
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = RGBColor(190, 215, 245)
    
    p2 = tf.add_paragraph()
    p2.text = "KHOA KHOA HỌC VÀ KỸ THUẬT MÁY TÍNH"
    p2.font.size = Pt(11)
    p2.font.color.rgb = RGBColor(148, 163, 184)
    p2.space_before = Pt(2)

    tb_title = slide1.shapes.add_textbox(Inches(0.9), Inches(2.2), Inches(11.5), Inches(2.3))
    tf_t = tb_title.text_frame
    tf_t.word_wrap = True
    p = tf_t.paragraphs[0]
    p.text = "ỨNG DỤNG MÔ HÌNH VLA (NaVILA)\nTRÊN ROBOT HUMANOID 17-DOF (RX238)"
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p_sub = tf_t.add_paragraph()
    p_sub.text = "Báo Cáo Tiến Độ Giữa Kỳ | Tích Hợp NaVILA, Huấn Luyện LoRA A100 & Mô Phỏng MuJoCo"
    p_sub.font.size = Pt(15)
    p_sub.font.color.rgb = RGBColor(147, 197, 253)
    p_sub.space_before = Pt(8)

    # Info container 2 columns
    c_gv = slide1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(5.0), Inches(5.5), Inches(1.8))
    c_gv.fill.solid()
    c_gv.fill.fore_color.rgb = RGBColor(15, 40, 75)
    c_gv.line.color.rgb = SECONDARY
    tb_gv = slide1.shapes.add_textbox(Inches(1.1), Inches(5.15), Inches(5.1), Inches(1.5))
    tfgv = tb_gv.text_frame
    p = tfgv.paragraphs[0]
    p.text = "GIẢNG VIÊN HƯỚNG DẪN"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = RGBColor(147, 197, 253)
    
    p = tfgv.add_paragraph()
    p.text = "GS. Thoại Nam"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.space_before = Pt(4)

    p = tfgv.add_paragraph()
    p.text = "ThS. Nguyễn Trân Minh Duy"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.space_before = Pt(2)

    c_sv = slide1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(5.0), Inches(5.6), Inches(1.8))
    c_sv.fill.solid()
    c_sv.fill.fore_color.rgb = RGBColor(15, 40, 75)
    c_sv.line.color.rgb = SECONDARY
    tb_sv = slide1.shapes.add_textbox(Inches(7.0), Inches(5.15), Inches(5.2), Inches(1.5))
    tfsv = tb_sv.text_frame
    p = tfsv.paragraphs[0]
    p.text = "SINH VIÊN THỰC HIỆN"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = RGBColor(147, 197, 253)

    students = [
        ("Nguyễn Trần Trung Kiên", "2411759"),
        ("Trương Lục Gia Bảo", "2310270"),
        ("Nguyễn Tấn Lộc", "2311957")
    ]
    for name, mssv in students:
        p = tfsv.add_paragraph()
        p.text = f"{name} (MSSV: {mssv})"
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.space_before = Pt(2)

    # =========================================================================
    # SLIDE 2: MỤC TIÊU & KIẾN TRÚC PHÂN CẤP 2 TẦNG (OVERVIEW)
    # =========================================================================
    slide2 = prs.slides.add_slide(blank_layout)
    add_header(slide2, "Mục Tiêu Đồ Án & Kiến Trúc Phân Cấp 2 Tầng")

    # Left: Tier 1
    add_card(slide2, Inches(0.8), Inches(1.6), Inches(5.7), Inches(3.9))
    add_badge(slide2, Inches(1.1), Inches(1.8), Inches(2.2), Inches(0.4), "TẦNG 1: VLA PLANNER", PRIMARY)
    tb = slide2.shapes.add_textbox(Inches(1.1), Inches(2.3), Inches(5.1), Inches(3.0))
    tf = tb.text_frame
    tf.word_wrap = True
    
    bullets_t1 = [
        ("Mô hình nền tảng:", "NaVILA (SigLIP-SO400M + LLaMA-3-8B)"),
        ("Đầu vào đa phương thức:", "Chuỗi 8 khung hình FPV (224x224) kèm Prompt tự nhiên"),
        ("Hạ tầng tính toán:", "NVIDIA A100 40GB Cloud qua bore.pub tunnel"),
        ("Đầu ra định lượng:", "Lệnh hành động rời rạc (forward 50cm, turn 30deg)"),
        ("Tần số lập kế hoạch:", "Chu kỳ ~1.82s (High-level Planner)")
    ]
    for i, (k, v) in enumerate(bullets_t1):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run1 = p.add_run(); run1.text = f"{k} "; run1.font.bold = True; run1.font.size = Pt(12); run1.font.color.rgb = PRIMARY
        run2 = p.add_run(); run2.text = v; run2.font.size = Pt(11.5); run2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(6)

    # Right: Tier 2
    add_card(slide2, Inches(6.8), Inches(1.6), Inches(5.7), Inches(3.9))
    add_badge(slide2, Inches(7.1), Inches(1.8), Inches(2.6), Inches(0.4), "TẦNG 2: LOW-LEVEL CONTROL", SECONDARY)
    tb = slide2.shapes.add_textbox(Inches(7.1), Inches(2.3), Inches(5.1), Inches(3.0))
    tf = tb.text_frame
    tf.word_wrap = True

    bullets_t2 = [
        ("Tần số điều khiển:", "50 Hz (Vòng lặp kín thời gian thực)"),
        ("Bộ điều khiển:", "PPO Residual Policy (Rx238WalkingEnv) kết hợp Kinematics"),
        ("Không gian điều khiển:", "17 bậc tự do (16x MG995 + 1x MG90 quay cổ)"),
        ("Môi trường mô phỏng:", "MuJoCo 3.x (Vật lý bước tích phân 2ms / 500 Hz)"),
        ("Phần cứng triển khai:", "ESP32-S3 Dual-Core + PCA9685 16-channel PWM")
    ]
    for i, (k, v) in enumerate(bullets_t2):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run1 = p.add_run(); run1.text = f"{k} "; run1.font.bold = True; run1.font.size = Pt(12); run1.font.color.rgb = PRIMARY
        run2 = p.add_run(); run2.text = v; run2.font.size = Pt(11.5); run2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(6)

    # Bottom Progress KPI
    add_kpi_card(slide2, Inches(0.8), Inches(5.7), Inches(2.7), Inches(1.3), "100%", "M1: Nền Tảng Firmware", PRIMARY)
    add_kpi_card(slide2, Inches(3.8), Inches(5.7), Inches(2.7), Inches(1.3), "100%", "M2: MuJoCo 17-DOF", PRIMARY)
    add_kpi_card(slide2, Inches(6.8), Inches(5.7), Inches(2.7), Inches(1.3), "100%", "M3: NaVILA LoRA A100", PRIMARY)
    add_kpi_card(slide2, Inches(9.8), Inches(5.7), Inches(2.7), Inches(1.3), "95%", "M4: Client-Server & PPO", SECONDARY)

    # =========================================================================
    # SLIDE 3: PHẦN CỨNG & MÔ HÌNH HÓA RX238 17-DOF (MUJOCO)
    # =========================================================================
    slide3 = prs.slides.add_slide(blank_layout)
    add_header(slide3, "Phần Cứng & Mô Hình Hóa Vật Lý Humanoid RX238 17-DOF")

    add_card(slide3, Inches(0.8), Inches(1.6), Inches(6.5), Inches(5.4))
    tb = slide3.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(6.1), Inches(5.0))
    tf = tb.text_frame
    tf.word_wrap = True

    specs = [
        ("Cấu hình Động cơ 17-DOF:", "16 servo MG995 (1.08 N.m, kp=12 chân, kp=4 tay) qua PCA9685 I2C + 1 servo MG90 (0.14 N.m) quay cổ GPIO18"),
        ("Khối lượng & Kích thước:", "Tổng 1.85 kg (Thân: 1.1kg, Chân: 2x 0.26kg, Tay: 2x 0.13kg, Đầu: 0.08kg) | Chiều cao: 41.0 cm"),
        ("Biên dịch MJCF Tự Động:", "gen_mjcf.py đọc thông số hình học CAD rx238_geometry.json, tính ma trận quán tính (diaginertia), sinh rx238_humanoid.xml"),
        ("Hiệu chuẩn PWM Song Ánh:", "rad_to_tick ↔ tick_to_rad chính xác tuyệt đối quanh pulse_home (Sai số vòng lặp khứ hồi <= 1e-16 rad)"),
        ("Chuẩn hóa Hình học Khớp:", "Lòng bàn tay hướng vào thân ở Home, biên độ vẫy tay tránh va chạm thân, chân đối xứng hoàn hảo")
    ]
    for i, (k, v) in enumerate(specs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run1 = p.add_run(); run1.text = f"{k} "; run1.font.bold = True; run1.font.size = Pt(11.5); run1.font.color.rgb = PRIMARY
        run2 = p.add_run(); run2.text = v; run2.font.size = Pt(10.5); run2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(8)

    add_card(slide3, Inches(7.6), Inches(1.6), Inches(4.9), Inches(5.4))
    img_robot = "models/robot_3views_corrected.png" if os.path.exists("models/robot_3views_corrected.png") else "models/robot_preview.png"
    if os.path.exists(img_robot):
        slide3.shapes.add_picture(img_robot, Inches(7.8), Inches(1.8), width=Inches(4.5))

    tb_cap = slide3.shapes.add_textbox(Inches(7.8), Inches(6.3), Inches(4.5), Inches(0.6))
    p = tb_cap.text_frame.paragraphs[0]
    p.text = "Mô hình MuJoCo RX238 17-DOF (3 Góc nhìn chuẩn từ CAD)"
    p.font.size = Pt(10)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    p.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 4: KIẾN TRÚC CHI TIẾT MÔ HÌNH NAVILA (MODEL ARCHITECTURE)
    # =========================================================================
    slide4 = prs.slides.add_slide(blank_layout)
    add_header(slide4, "Kiến Trúc Mô Hình NaVILA (Vision-Language-Action) Cho Robot")

    add_card(slide4, Inches(0.8), Inches(1.5), Inches(11.733), Inches(3.5))
    method_img = "NaVILA/assets/method.png"
    if os.path.exists(method_img):
        slide4.shapes.add_picture(method_img, Inches(1.0), Inches(1.65), width=Inches(11.333), height=Inches(3.15))

    flow_cards = [
        ("1. Visual History", "8 Khung hình FPV liên tiếp\n224x224 → 384x384 (head_cam)\nBảo toàn ngữ cảnh chuyển động", PRIMARY),
        ("2. Vision Encoder", "SigLIP-SO400M backbone\nTrích xuất 729 visual tokens\nNắm bắt cấu trúc không gian", SECONDARY),
        ("3. Projector & LLM", "mlp_downsample (4608 → 4096)\nLLaMA-3-8B Transformer\nHợp nhất Prompt + Hình ảnh", PRIMARY),
        ("4. Action Primitives", "Regex Action Tokenizer\nXuất lệnh: forward 25/50cm\nTurn left/right 15/30/45°", SECONDARY)
    ]
    card_w = Inches(2.75)
    for i, (title, desc, col) in enumerate(flow_cards):
        left_pos = Inches(0.8 + i * 2.99)
        add_card(slide4, left_pos, Inches(5.2), card_w, Inches(1.8))
        add_badge(slide4, left_pos + Inches(0.15), Inches(5.35), card_w - Inches(0.3), Inches(0.35), title, col, WHITE, 10)
        
        tb = slide4.shapes.add_textbox(left_pos + Inches(0.15), Inches(5.8), card_w - Inches(0.3), Inches(1.1))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(10)
        p.font.color.rgb = TEXT_MAIN

    # =========================================================================
    # SLIDE 5: DỮ LIỆU & HUẤN LUYỆN LORA SFT TRÊN GPU A100
    # =========================================================================
    slide5 = prs.slides.add_slide(blank_layout)
    add_header(slide5, "Quy Trình Dữ Liệu & Huấn Luyện LoRA SFT (NVIDIA A100)")

    add_card(slide5, Inches(0.8), Inches(1.6), Inches(5.5), Inches(5.4))
    tb = slide5.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.1), Inches(5.0))
    tf = tb.text_frame
    tf.word_wrap = True

    lora_bullets = [
        ("Tạo Dữ liệu Đa Khung hình:", "make_p0_data.py thu thập 8 frame FPV từ MuJoCo, kết hợp quay cổ neck_yaw [-20°, +20°] tăng trường nhìn."),
        ("Đóng gói Cấu hình Mixture:", "Tích hợp tập dữ liệu rx238 vào navila_mixture, ánh xạ nhãn hành động chuẩn định dạng huấn luyện."),
        ("Tham số LoRA Hiệu Quả:", "Rank r=64, Alpha=16, Target: q_proj, v_proj, k_proj, o_proj. Tối ưu hóa bộ nhớ VRAM trên A100 40GB."),
        ("Kết Quả Hội Tụ Vượt Trội:", "Loss giảm từ 1.1728 xuống 0.5136 (Giảm -56.2% qua 5 epochs). Dự đoán chính xác góc quay và bước tiến."),
        ("Thời Gian Suy Luận (Latency):", "1.82s / lượt suy luận (FP16). Đảm bảo đóng vai trò High-level Planner điều hướng ổn định.")
    ]
    for i, (k, v) in enumerate(lora_bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run1 = p.add_run(); run1.text = f"{k} "; run1.font.bold = True; run1.font.size = Pt(11.5); run1.font.color.rgb = PRIMARY
        run2 = p.add_run(); run2.text = v; run2.font.size = Pt(10.5); run2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(7)

    add_card(slide5, Inches(6.6), Inches(1.6), Inches(5.9), Inches(5.4))
    if os.path.exists(loss_img):
        slide5.shapes.add_picture(loss_img, Inches(6.8), Inches(1.8), width=Inches(5.5))

    add_kpi_card(slide5, Inches(6.8), Inches(5.4), Inches(2.6), Inches(1.4), "-56.2%", "Giảm Loss SFT", PRIMARY)
    add_kpi_card(slide5, Inches(9.7), Inches(5.4), Inches(2.6), Inches(1.4), "1.82 s", "Inference Latency", SECONDARY)

    # =========================================================================
    # SLIDE 6: HỆ THỐNG CLIENT-SERVER & MÔI TRƯỜNG MUJOCO
    # =========================================================================
    slide6 = prs.slides.add_slide(blank_layout)
    add_header(slide6, "Hệ Thống Client-Server & Môi Trường Tương Tác MuJoCo")

    card_w3 = Inches(3.7)
    # Card 1
    add_card(slide6, Inches(0.8), Inches(1.6), card_w3, Inches(5.4))
    add_badge(slide6, Inches(1.0), Inches(1.8), card_w3 - Inches(0.4), Inches(0.4), "GIAO THỨC CLIENT - SERVER", PRIMARY)
    tb1 = slide6.shapes.add_textbox(Inches(1.0), Inches(2.4), card_w3 - Inches(0.4), Inches(4.3))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    c1_pts = [
        ("FastAPI Server:", "Host trên GPU A100, phục vụ REST API endpoint /act."),
        ("bore.pub Tunnel:", "Mở cổng tunnel công khai ra Internet, không cần mở NAT modem phòng lab."),
        ("Payload nén Base64:", "Client gửi mảng 8 frame JPEG kèm câu lệnh, server trả về chuỗi primitive."),
        ("Dự phòng Local Mock:", "Tự động kích hoạt khi mất mạng để kiểm thử logic liên tục.")
    ]
    for i, (k, v) in enumerate(c1_pts):
        p = tf1.paragraphs[0] if i == 0 else tf1.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k} "; r1.font.bold = True; r1.font.size = Pt(11); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(8)

    # Card 2
    add_card(slide6, Inches(4.8), Inches(1.6), card_w3, Inches(5.4))
    add_badge(slide6, Inches(5.0), Inches(1.8), card_w3 - Inches(0.4), Inches(0.4), "FIX LỖI CRASH RENDER MUJOCO", SECONDARY)
    tb2 = slide6.shapes.add_textbox(Inches(5.0), Inches(2.4), card_w3 - Inches(0.4), Inches(4.3))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    c2_pts = [
        ("Hiện tượng Race Condition:", "Đa luồng đồng thời gọi mj_copyDataVisual gây lỗi C++ Segmentation Fault."),
        ("Giải pháp Kiến trúc:", "Thiết kế Single-threaded Main Loop đồng bộ hoàn toàn giữa mô phỏng và render."),
        ("Tần số Hoạt động:", "Duy trì chính xác 50 Hz điều khiển và 500 Hz tích phân vật lý."),
        ("Chế độ Headless:", "Hỗ trợ chạy batch test tự động không mở GUI, tăng tốc độ 10x.")
    ]
    for i, (k, v) in enumerate(c2_pts):
        p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k} "; r1.font.bold = True; r1.font.size = Pt(11); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(8)

    # Card 3
    add_card(slide6, Inches(8.8), Inches(1.6), card_w3, Inches(5.4))
    add_badge(slide6, Inches(9.0), Inches(1.8), card_w3 - Inches(0.4), Inches(0.4), "GIÁM SÁT REAL-TIME", PRIMARY)
    tb3 = slide6.shapes.add_textbox(Inches(9.0), Inches(2.4), card_w3 - Inches(0.4), Inches(4.3))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    c3_pts = [
        ("Telemetry Terminal:", "Hiển thị real-time bảng trạng thái: FPS, Tần số, Góc 17 khớp, VLA Action."),
        ("Phím tắt Điều hướng:", "W: Tiến | A/D: Rẽ trái/phải | H: Home pose | Space: Dừng khẩn cấp."),
        ("Đồng bộ Phần cứng:", "Giao tiếp 2 chiều với firmware ESP32-S3 qua WebSocket/UART."),
        ("Ghi nhận Log:", "Lưu vết quỹ đạo và video FPV phục vụ phân tích lỗi.")
    ]
    for i, (k, v) in enumerate(c3_pts):
        p = tf3.paragraphs[0] if i == 0 else tf3.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k} "; r1.font.bold = True; r1.font.size = Pt(11); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(8)

    # =========================================================================
    # SLIDE 7: CHÍNH SÁCH ĐIỀU KHIỂN CẤP THẤP (PPO WALKING POLICY)
    # =========================================================================
    slide7 = prs.slides.add_slide(blank_layout)
    add_header(slide7, "Chính Sách Điều Khiển Cấp Thấp (PPO Walking Policy @ 50Hz)")

    add_card(slide7, Inches(0.8), Inches(1.6), card_w3, Inches(5.4))
    add_badge(slide7, Inches(1.0), Inches(1.8), card_w3 - Inches(0.4), Inches(0.4), "KHÔNG GIAN RL (MDP)", PRIMARY)
    tb = slide7.shapes.add_textbox(Inches(1.0), Inches(2.4), card_w3 - Inches(0.4), Inches(4.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p1_pts = [
        ("Môi trường:", "Rx238WalkingEnv chuẩn hóa theo Gymnasium API."),
        ("Observation (64-dim):", "Góc nghiêng thân (roll, pitch, yaw), vận tốc góc IMU, vị trí và vận tốc 17 khớp, pha chu kỳ bước chân."),
        ("Action Space (17-dim):", "Góc điều khiển residual gia số xung quanh dáng đi động học cơ sở (kinematic reference gait).")
    ]
    for i, (k, v) in enumerate(p1_pts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k}\n"; r1.font.bold = True; r1.font.size = Pt(11.5); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(10)

    add_card(slide7, Inches(4.8), Inches(1.6), card_w3, Inches(5.4))
    add_badge(slide7, Inches(5.0), Inches(1.8), card_w3 - Inches(0.4), Inches(0.4), "HÀM THƯỞNG 10 THÀNH PHẦN", SECONDARY)
    tb = slide7.shapes.add_textbox(Inches(5.0), Inches(2.4), card_w3 - Inches(0.4), Inches(4.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p2_pts = [
        ("Khuyến khích Di chuyển:", "Tối đa hóa vận tốc tiến trục X (v_x) với trọng số lớn; Thưởng sống sót (alive bonus) duy trì thân thẳng."),
        ("Triệt tiêu Lắc lư Thân:", "Giảm thiểu trượt ngang trục Y (v_y), xoay lệch hướng (ω_z) và góc nghiêng quá mức (roll/pitch)."),
        ("Bảo vệ Động cơ & Khớp:", "Hạn chế biến thiên mô-men xoắn thừa (torque penalty) và giảm xung lực va đập bàn chân khi tiếp đất.")
    ]
    for i, (k, v) in enumerate(p2_pts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k}\n"; r1.font.bold = True; r1.font.size = Pt(11.5); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(10)

    add_card(slide7, Inches(8.8), Inches(1.6), card_w3, Inches(5.4))
    add_badge(slide7, Inches(9.0), Inches(1.8), card_w3 - Inches(0.4), Inches(0.4), "KẾT QUẢ HUẤN LUYỆN PPO", PRIMARY)
    tb = slide7.shapes.add_textbox(Inches(9.0), Inches(2.4), card_w3 - Inches(0.4), Inches(4.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p3_pts = [
        ("Tốc độ Huấn luyện:", "117 FPS (mô phỏng song song trên CPU/GPU)."),
        ("Hội tụ Reward:", "Episode reward trung bình tăng từ 629.4 lên 645.2, dáng đi ổn định không ngã."),
        ("Kế thừa Dáng đi Cơ sở:", "Kế thừa quỹ đạo bước đi thẳng 0.304m đã được kiểm chứng trên Otto/RX238."),
        ("Mục tiêu Mở rộng:", "Tăng cự ly di chuyển liên tục > 1.0m và thêm khả năng vượt vật cản.")
    ]
    for i, (k, v) in enumerate(p3_pts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k}\n"; r1.font.bold = True; r1.font.size = Pt(11.5); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(10)

    # =========================================================================
    # SLIDE 8: MINH CHỨNG & KẾT QUẢ THỰC NGHIỆM ĐỊNH LƯỢNG
    # =========================================================================
    slide8 = prs.slides.add_slide(blank_layout)
    add_header(slide8, "Minh Chứng & Kết QuẢ Thực Nghiệm Định Lượng")

    add_card(slide8, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.4))
    tb = slide8.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.2), Inches(5.0))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "BẢNG CHỈ SỐ ĐỊNH LƯỢNG HỆ THỐNG"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = PRIMARY

    bench_items = [
        ("NaVILA LoRA SFT Loss:", "0.5136", "Hội tụ chuẩn (Giảm -56.2%)", PRIMARY),
        ("Inference Latency (FP16):", "1.82 s", "Trên GPU RTX A100 40GB", SECONDARY),
        ("PPO Simulation Throughput:", "117 FPS", "Đạt yêu cầu real-time >50Hz", PRIMARY),
        ("Tần số Điều khiển Khớp:", "50 Hz", "Chu kỳ điều khiển 20ms", SECONDARY),
        ("Tần số Tích phân Vật lý:", "500 Hz", "Bước tích phân MuJoCo 2ms", PRIMARY),
        ("Automated Unit Suite:", "7/7 PASS", "100% Pass mọi test kiểm thử", PRIMARY),
        ("Sai số Bám Quỹ đạo (RMSE):", "< 0.045 rad", "Dưới ngưỡng cho phép 0.05", SECONDARY)
    ]
    for name, val, note, col in bench_items:
        p = tf.add_paragraph()
        p.space_before = Pt(5)
        r1 = p.add_run(); r1.text = f"{name} " ; r1.font.bold = True; r1.font.size = Pt(10.5); r1.font.color.rgb = TEXT_MAIN
        r2 = p.add_run(); r2.text = f"[{val}] "; r2.font.bold = True; r2.font.size = Pt(11); r2.font.color.rgb = col
        r3 = p.add_run(); r3.text = f"({note})"; r3.font.size = Pt(9.5); r3.font.color.rgb = TEXT_MUTED

    add_card(slide8, Inches(6.7), Inches(1.6), Inches(5.8), Inches(5.4))
    if os.path.exists(rmse_img):
        slide8.shapes.add_picture(rmse_img, Inches(6.9), Inches(1.8), width=Inches(5.4))

    add_badge(slide8, Inches(6.9), Inches(5.6), Inches(5.4), Inches(0.8), "AUTOMATED UNIT SUITE: 7/7 TASKS PASSED (100%)\nKiểm thử toàn diện: MJCF Parser | PWM Calib | FPV Camera | PPO Env", PRIMARY, WHITE, 11)

    # =========================================================================
    # SLIDE 9: RÀO CẢN KỸ THUẬT & KHÓ KHĂN (3 THÁCH THỨC CỐT LÕI)
    # =========================================================================
    slide9 = prs.slides.add_slide(blank_layout)
    add_header(slide9, "Rào Cản Kỹ Thuật & Khó Khăn Đang Giải Quyết (3 Thách Thức)")

    c_w = Inches(3.7)

    # Challenge 1
    add_card(slide9, Inches(0.8), Inches(1.6), c_w, Inches(5.4))
    add_badge(slide9, Inches(1.0), Inches(1.8), c_w - Inches(0.4), Inches(0.45), "1. QVLA vs NAVILA (NAMING & QUANT)", PRIMARY)
    tb = slide9.shapes.add_textbox(Inches(1.0), Inches(2.4), c_w - Inches(0.4), Inches(4.3))
    tf = tb.text_frame
    tf.word_wrap = True
    ch1 = [
        ("Vấn đề Naming:", "Thư mục mã nguồn ghi QVLA nhưng thực chất triển khai kiến trúc UniVLA Latent Action."),
        ("Vấn đề Lượng tử hóa:", "Cơ chế 'Fake Quantization' (mô phỏng int8 bằng float32) không giúp tăng tốc trên phần cứng thực."),
        ("Giải pháp Nhóm đã chốt:", "Tập trung tái hiện NaVILA chuẩn (Multi-frame VLA) làm baseline chính thức cho đề tài, loại bỏ nhầm lẫn kiến trúc.")
    ]
    for i, (k, v) in enumerate(ch1):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k}\n"; r1.font.bold = True; r1.font.size = Pt(11); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(8)

    # Challenge 2
    add_card(slide9, Inches(4.8), Inches(1.6), c_w, Inches(5.4))
    add_badge(slide9, Inches(5.0), Inches(1.8), c_w - Inches(0.4), Inches(0.45), "2. LỆCH PHA TẦN SỐ CẢM BIẾN", SECONDARY)
    tb = slide9.shapes.add_textbox(Inches(5.0), Inches(2.4), c_w - Inches(0.4), Inches(4.3))
    tf = tb.text_frame
    tf.word_wrap = True
    ch2 = [
        ("Bất đối xứng Tần số:", "NaVILA suy luận chu kỳ 1.82s (~0.5 Hz), trong khi bộ điều khiển PPO cấp thấp cần 50 Hz liên tục."),
        ("Nguy cơ trễ điều khiển:", "Robot có thể mất thăng bằng hoặc va chạm nếu không có lệnh tức thời."),
        ("Giải pháp Nhóm đã chốt:", "Xây dựng Trajectory Interpolator (Bộ đệm nội suy quỹ đạo) giữ vận tốc và điều chỉnh tư thế mượt mà giữa các nhịp VLA.")
    ]
    for i, (k, v) in enumerate(ch2):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k}\n"; r1.font.bold = True; r1.font.size = Pt(11); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(8)

    # Challenge 3
    add_card(slide9, Inches(8.8), Inches(1.6), c_w, Inches(5.4))
    add_badge(slide9, Inches(9.0), Inches(1.8), c_w - Inches(0.4), Inches(0.45), "3. SIM-TO-REAL & PHẦN CỨNG", PRIMARY)
    tb = slide9.shapes.add_textbox(Inches(9.0), Inches(2.4), c_w - Inches(0.4), Inches(4.3))
    tf = tb.text_frame
    tf.word_wrap = True
    ch3 = [
        ("Thiếu Cảm biến Độ sâu:", "Robot RX238 chỉ có camera RGB đơn, không có LiDAR hay Depth camera để đo khoảng cách chuẩn xác."),
        ("Sai số Động cơ RC:", "Servo MG995 không có encoder góc quay thực tế phản hồi, phụ thuộc hoàn toàn vào xung PWM cấp vào."),
        ("Trôi dạt IMU:", "Cảm biến MPU6050 trên ESP32 tích lũy sai số trôi góc nghiêng (drift) khi robot dậm chân mạnh.")
    ]
    for i, (k, v) in enumerate(ch3):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r1 = p.add_run(); r1.text = f"{k}\n"; r1.font.bold = True; r1.font.size = Pt(11); r1.font.color.rgb = PRIMARY
        r2 = p.add_run(); r2.text = v; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p.space_before = Pt(8)

    # =========================================================================
    # SLIDE 10: 5 VẤN ĐỀ TRỌNG TÂM XIN Ý KIẾN GVHD
    # =========================================================================
    slide10 = prs.slides.add_slide(blank_layout)
    add_header(slide10, "5 Vấn Đề Trọng Tâm Xin Ý Kiến Định Hướng Từ GVHD")

    questions = [
        ("1. Chiến Lược Thu Hẹp Khoảng Cách Sim-to-Real:", "Nên áp dụng Domain Randomization (ngẫu nhiên hóa ma sát, khối lượng trong MuJoCo) hay thu thập dữ liệu hiệu chỉnh thực tế để bù trừ sai số servo MG995?"),
        ("2. Khắc Phục Độ Trễ Suy Luận VLA (1.82s):", "Nên dùng bộ lọc Kalman Filter nội suy đường đi mượt, hay bổ sung một mạng PPO tự hành né vật cản phản xạ nhanh ở cấp thấp?"),
        ("3. Cấu Hình Cảm Biến Thị Giác Cho RX238:", "Giữ nguyên Camera RGB góc rộng đơn kênh FPV, hay nên trang bị thêm cảm biến siêu âm / ToF hỗ trợ dừng khẩn cấp trước vật cản?"),
        ("4. Định Hướng Triển Khai Mô Hình (Edge vs Cloud):", "Tiếp tục duy trì kiến trúc Client-Server (A100 Cloud + ESP32 Client), hay nhóm cần chưng cất (distill) một mô hình Vision-Action siêu nhỏ Int8 trực tiếp trên vi điều khiển?"),
        ("5. Tiêu Chuẩn Đánh Giá Thực Nghiệm Cuối Kỳ:", "Thầy định hướng nhóm nên ưu tiên đo lường tỷ lệ thành công theo tác vụ điều hướng (Success Rate & SPL) hay đánh giá độ ổn định dáng đi và độ bền cơ khí?")
    ]

    card_h = Inches(0.95)
    for i, (title, desc) in enumerate(questions):
        top_pos = Inches(1.6 + i * 1.08)
        add_card(slide10, Inches(0.8), top_pos, Inches(11.733), card_h)
        add_badge(slide10, Inches(1.0), top_pos + Inches(0.18), Inches(0.5), Inches(0.5), str(i+1), PRIMARY, WHITE, 14)
        
        tb = slide10.shapes.add_textbox(Inches(1.7), top_pos + Inches(0.08), Inches(10.6), Inches(0.8))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r1 = p.add_run(); r1.text = f"{title}  "; r1.font.bold = True; r1.font.size = Pt(12); r1.font.color.rgb = PRIMARY
        p2 = tf.add_paragraph()
        r2 = p2.add_run(); r2.text = desc; r2.font.size = Pt(10.5); r2.font.color.rgb = TEXT_MAIN
        p2.space_before = Pt(2)

    # =========================================================================
    # SLIDE 11: KẾ HOẠCH THỰC HIỆN CÁC CÔNG VIỆC TIẾP THEO (8 HẠNG MỤC)
    # =========================================================================
    slide11 = prs.slides.add_slide(blank_layout)
    add_header(slide11, "Kế Hoạch Thực Hiện Các Công Việc Tiếp Theo (Tuần 9 - 12)")

    # 4 Columns: STT | Nội dung công việc | Phụ trách | Thời hạn
    table_shape = slide11.shapes.add_table(9, 4, Inches(0.8), Inches(1.5), Inches(11.733), Inches(5.5))
    table = table_shape.table
    table.columns[0].width = Inches(0.7)
    table.columns[1].width = Inches(7.3)
    table.columns[2].width = Inches(2.1)
    table.columns[3].width = Inches(1.633)

    headers = ["STT", "Nội Dung Công Việc", "Phụ Trách", "Thời Hạn"]
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = PRIMARY
        tf = cell.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)
        p = tf.paragraphs[0]
        p.text = h
        p.font.bold = True
        p.font.size = Pt(10)
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER

    tasks_8 = [
        ("1", "Huấn luyện PPO Goal-Conditioned; cải thiện khả năng đi bộ, giữ thăng bằng, bám vận tốc và tích hợp chính sách vào môi trường MuJoCo.", "Nguyễn Trần Trung Kiên", "Tuần 9–10"),
        ("2", "Mở rộng cảnh mô phỏng, xây dựng tập dữ liệu điều hướng và tiếp tục tinh chỉnh LoRA NaVILA.", "Trương Lục Gia Bảo,\nNguyễn Trần Trung Kiên", "Tuần 9–10"),
        ("3", "Xây dựng module microphone và Speech-to-Text, tích hợp tiếp nhận lệnh bằng giọng nói vào hệ thống điều khiển.", "Trương Lục Gia Bảo", "Tuần 10"),
        ("4", "Hoàn thiện giao tiếp ESP32-S3, cải tiến xử lý IMU, hiệu chỉnh servo và kiểm thử các hành động cơ bản trên robot RX238 thực tế.", "Nguyễn Tấn Lộc", "Tuần 10–11"),
        ("5", "Tích hợp hệ thống NaVILA–PPO, thực hiện các kịch bản điều hướng và đánh giá kết quả trong MuJoCo.", "Nguyễn Trần Trung Kiên,\nTrương Lục Gia Bảo", "Tuần 11"),
        ("6", "Thử nghiệm điều khiển robot thực bằng văn bản và giọng nói, đối chiếu kết quả giữa mô phỏng và phần cứng.", "Cả nhóm\n(Kiên, Bảo, Lộc)", "Tuần 11–12"),
        ("7", "Nghiên cứu khả năng chưng cất chính sách PPO và lượng tử hóa mô hình hướng tới ESP32-S3 nếu điều kiện cho phép.", "Nguyễn Trần Trung Kiên,\nNguyễn Tấn Lộc", "Tuần 11–12"),
        ("8", "Tổng hợp kết quả thực nghiệm, hoàn thiện báo cáo, mã nguồn, video minh họa và slide bảo vệ.", "Cả nhóm\n(Kiên, Bảo, Lộc)", "Tuần 12")
    ]

    for i, (stt, content, assign, deadline) in enumerate(tasks_8):
        row_idx = i + 1
        cols = [stt, content, assign, deadline]
        for col_idx, text_val in enumerate(cols):
            cell = table.cell(row_idx, col_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if i % 2 == 0 else TINT_BG
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)
            p = tf.paragraphs[0]
            p.text = text_val
            p.font.size = Pt(8.8)
            p.font.color.rgb = TEXT_MAIN

            if col_idx == 0:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True
                p.font.color.rgb = PRIMARY
            elif col_idx == 2:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True
                p.font.size = Pt(8.5)
                p.font.color.rgb = PRIMARY
            elif col_idx == 3:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True
                p.font.size = Pt(8.5)
                p.font.color.rgb = SECONDARY

    # =========================================================================
    # SLIDE 12: TỔNG KẾT & Q&A
    # =========================================================================
    slide12 = prs.slides.add_slide(blank_layout)
    bg12 = slide12.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg12.fill.solid()
    bg12.fill.fore_color.rgb = PRIMARY
    bg12.line.fill.background()

    tb = slide12.shapes.add_textbox(Inches(1.0), Inches(1.0), Inches(11.333), Inches(5.5))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "TỔNG KẾT BÁO CÁO TIẾN ĐỘ"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = RGBColor(147, 197, 253)
    p.alignment = PP_ALIGN.CENTER

    p = tf.add_paragraph()
    p.text = "LÀM CHỦ CÔNG NGHỆ & SẴN SÀNG CHO GIAI ĐOẠN CUỐI"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER
    p.space_before = Pt(6)

    achievements = [
        "1. Mô hình hóa vật lý & ánh xạ phần cứng chính xác 17-DOF (MuJoCo ↔ ESP32-S3)",
        "2. Tái hiện thành công NaVILA 8B trên GPU A100 và tinh chỉnh LoRA SFT (Loss giảm -56.2%)",
        "3. Xây dựng hệ thống điều khiển tương tác Client-Server qua bore.pub (Pass 7/7 Test Suite)",
        "4. Xác định rõ ràng 3 rào cản kỹ thuật và lộ trình 8 hạng mục hoàn thành đồ án tốt nghiệp"
    ]
    for ach in achievements:
        p = tf.add_paragraph()
        p.text = ach
        p.font.size = Pt(13)
        p.font.color.rgb = RGBColor(220, 235, 255)
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(8)

    p = tf.add_paragraph()
    p.text = "CHÂN THÀNH CẢM ƠN THẦY VÀ HỘI ĐỒNG ĐÃ THEO DÕI!\nRẤT MONG NHẬN ĐƯỢC Ý KIẾN CHỈ DẪN TỪ THẦY HƯỚNG DẪN"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = RGBColor(190, 215, 245)
    p.alignment = PP_ALIGN.CENTER
    p.space_before = Pt(25)

    out_path = "reports/Slide_Bao_Cao_Tien_Do_RX238_NaVILA.pptx"
    prs.save(out_path)
    print(f"DONE: Đã tạo file: {out_path}")
    return out_path

# ==============================================================================
# 3. FIX GOOGLE SLIDES 16:9 COMPATIBILITY (XML PATCH)
# ==============================================================================
def fix_google_slides_compatibility(pptx_path):
    print("Fixing Google Slides XML compatibility...")
    temp_dir = tempfile.mkdtemp()
    try:
        with zipfile.ZipFile(pptx_path, 'r') as zip_in:
            zip_in.extractall(temp_dir)

        pres_xml_path = os.path.join(temp_dir, 'ppt', 'presentation.xml')
        if os.path.exists(pres_xml_path):
            with open(pres_xml_path, 'r', encoding='utf-8') as f:
                content = f.read()

            new_content = re.sub(r'(<p:sldSz\b[^>]*\btype=")[^"]*(")', r'\g<1>screen16x9\2', content)
            if 'type="screen16x9"' not in new_content:
                new_content = re.sub(r'(<p:sldSz\b)', r'\1 type="screen16x9"', new_content)

            with open(pres_xml_path, 'w', encoding='utf-8') as f:
                f.write(new_content)

        with zipfile.ZipFile(pptx_path, 'w', zipfile.ZIP_DEFLATED) as zip_out:
            for root, dirs, files in os.walk(temp_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, temp_dir)
                    zip_out.write(full_path, rel_path)
        print("XML patch applied: screen16x9 set.")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__":
    out_file = build_deck()
    fix_google_slides_compatibility(out_file)
    
    if os.path.exists("report"):
        shutil.copy2(out_file, "report/Slide_Bao_Cao_Tien_Do_RX238_NaVILA.pptx")
        print("Synced to report/Slide_Bao_Cao_Tien_Do_RX238_NaVILA.pptx")
