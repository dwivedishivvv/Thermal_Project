import re

with open(r'd:\Thermal_Project\report\generate_pptx.py', 'r', encoding='utf-8') as f:
    code = f.read()

replacements = {
    'RGBColor(0x0D, 0x11, 0x1F)': 'RGBColor(0xF0, 0xF4, 0xF8)',
    'RGBColor(0x14, 0x1A, 0x2E)': 'RGBColor(0xFF, 0xFF, 0xFF)',
    'RGBColor(0x00, 0xD4, 0xFF)': 'RGBColor(0x02, 0x77, 0xBD)',
    'RGBColor(0xFF, 0x6B, 0x35)': 'RGBColor(0xE6, 0x4A, 0x19)',
    'RGBColor(0x7B, 0x2F, 0xBE)': 'RGBColor(0x6A, 0x1B, 0x9A)',
    'RGBColor(0x00, 0xE6, 0x76)': 'RGBColor(0x2E, 0x7D, 0x32)',
    'RGBColor(0xFF, 0xFF, 0xFF)': 'RGBColor(0x21, 0x21, 0x21)',
    'RGBColor(0xB0, 0xBE, 0xC5)': 'RGBColor(0x54, 0x6E, 0x7A)',
    'RGBColor(0xFF, 0xD6, 0x00)': 'RGBColor(0xF5, 0x7F, 0x17)',
    'RGBColor(0xFF, 0x4D, 0x4D)': 'RGBColor(0xC6, 0x28, 0x28)',
    'RGBColor(0xA8, 0xFF, 0x78)': 'RGBColor(0x1B, 0x5E, 0x20)',
    'RGBColor(0x0A, 0x0E, 0x1A)': 'RGBColor(0xE8, 0xEA, 0xED)',
    
    'RGBColor(0x07, 0x0A, 0x18)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x0E, 0x17, 0x30)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x1A, 0x08, 0x08)': 'RGBColor(0xFF, 0xEB, 0xEE)',
    'RGBColor(0x05, 0x18, 0x0E)': 'RGBColor(0xE8, 0xF5, 0xE9)',
    'RGBColor(0x10, 0x10, 0x05)': 'RGBColor(0xFF, 0xF8, 0xE1)',
    'RGBColor(0x06, 0x0E, 0x1E)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x0A, 0x14, 0x24)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x0C, 0x16, 0x28)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x08, 0x14, 0x26)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x07, 0x10, 0x22)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x0A, 0x16, 0x2C)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x0C, 0x14, 0x22)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x07, 0x0D, 0x1C)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x0C, 0x14, 0x24)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x08, 0x12, 0x22)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x0E, 0x1C, 0x2E)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x06, 0x0C, 0x1C)': 'RGBColor(0xE3, 0xF2, 0xFD)',
    'RGBColor(0x08, 0x10, 0x1E)': 'RGBColor(0xE3, 0xF2, 0xFD)',
}

for k, v in replacements.items():
    code = code.replace(k, v)

emoji_map = {
    '"ThermoVision AI"': '"ThermoVision AI 🌡️📸"',
    '"Project Overview & Problem Statement"': '"Project Overview & Problem Statement 🎯"',
    '"System Architecture - 3-Layer End-to-End System"': '"System Architecture 🏗️"',
    '"Model 1 - Stable Diffusion v1.5"': '"Model 1 - Stable Diffusion v1.5 🧠"',
    '"Model 2 - ControlNet"': '"Model 2 - ControlNet 🎛️"',
    '"Model 3 - LoRA Fine-Tuning (Low-Rank Adaptation)"': '"Model 3 - LoRA Fine-Tuning 🚀"',
    '"Training Pipeline - Step-by-Step Forward + Backward Pass"': '"Training Pipeline 🔄"',
    '"Inference Pipeline - How an Image is Generated"': '"Inference Pipeline ⚡"',
    '"Dataset & Data Preparation Pipeline"': '"Dataset & Data Preparation 📂"',
    '"VRAM Management & Memory Optimizations"': '"VRAM Management & Optimizations 💾"',
    '"Backend API - FastAPI + Uvicorn"': '"Backend API 🌐"',
    '"Noise Schedulers - DDPM (Training) vs UniPC (Inference)"': '"Noise Schedulers 🕒"',
    '"Complete Technology Stack"': '"Complete Technology Stack 🛠️"',
    '"Key Code Snippets"': '"Key Code Snippets 💻"',
    '"Results, Performance & Evaluation"': '"Results & Evaluation 📊"',
    '"Challenges Faced & Solutions Applied"': '"Challenges & Solutions 🚧"',
    '"Frontend Web Interface"': '"Frontend Web Interface 🖥️"',
    '"Limitations, Future Work & Applications"': '"Limitations & Future Work 🔮"',
    '"Thank You"': '"Thank You 🙌"',
    
    '"FRONTEND"': '"FRONTEND 🖥️"',
    '"BACKEND API"': '"BACKEND API ⚙️"',
    '"AI PIPELINE"': '"AI PIPELINE 🤖"',
    
    '"VAE Encoder/Decoder"': '"VAE Encoder/Decoder 📦"',
    '"CLIP Text Encoder"': '"CLIP Text Encoder 📝"',
    '"UNet 2D Conditional"': '"UNet 2D Conditional 🧮"',
    '"Noise Scheduler"': '"Noise Scheduler ⏱️"',
    
    '"Browser\\nUpload"': '"Browser\\nUpload 📤"',
    '"Validation\\n& Sanitize"': '"Validation\\n& Sanitize 🛡️"',
    '"Image\\nPreprocess"': '"Image\\nPreprocess 🖼️"',
    '"ControlNet\\n+ SD Infer"': '"ControlNet\\n+ SD Infer 🧠"',
    '"VAE\\nDecoding"': '"VAE\\nDecoding 🧩"',
    '"Save &\\nReturn PNG"': '"Save &\\nReturn PNG 💾"',
}

for k, v in emoji_map.items():
    code = code.replace(k, v)

with open(r'd:\Thermal_Project\report\generate_pptx.py', 'w', encoding='utf-8') as f:
    f.write(code)

print('Transformation complete.')
