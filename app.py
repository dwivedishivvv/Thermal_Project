import sys
from pathlib import Path

# Ensure the backend module is discoverable
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
from PIL import Image

from backend.pipeline.loader import load_pipeline, get_pipeline, is_pipeline_ready
from backend.pipeline.inference import InferenceRequest, run_inference, DEFAULT_POSITIVE_PROMPT, DEFAULT_NEGATIVE_PROMPT

# Load the AI pipeline before starting the Gradio interface
print("Loading Stable Diffusion Pipeline...")
load_pipeline()
print("Pipeline loaded successfully!")

def generate_image(
    input_image: Image.Image,
    prompt: str,
    negative_prompt: str,
    num_steps: int,
    guidance_scale: float,
    controlnet_scale: float,
    seed: int
):
    """
    Gradio inference wrapper.
    """
    if input_image is None:
        return None, "Please upload a thermal image first."
        
    if not is_pipeline_ready():
        return None, "Pipeline is not ready yet."
        
    request = InferenceRequest(
        image=input_image.convert("RGB"),
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_steps=int(num_steps),
        guidance_scale=float(guidance_scale),
        controlnet_scale=float(controlnet_scale),
        seed=int(seed)
    )
    
    pipeline = get_pipeline()
    
    try:
        result = run_inference(pipeline, request)
        info = (f"Seed: {result.seed}\n"
                f"Elapsed: {result.elapsed_sec:.2f}s\n"
                f"Steps: {result.steps}\n"
                f"Guidance: {result.guidance}")
        return result.image, info
    except Exception as e:
        return None, f"Error generating image: {str(e)}"

# Define Gradio Blocks UI
with gr.Blocks(title="ThermoVision AI") as demo:
    gr.Markdown("# Thermal-to-RGB Image Translation")
    gr.Markdown("Upload a thermal image to generate a photorealistic RGB equivalent using Stable Diffusion v1.5 + ControlNet.")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Input Thermal Image")
            
            prompt = gr.Textbox(
                label="Prompt", 
                value=DEFAULT_POSITIVE_PROMPT,
                lines=2
            )
            
            negative_prompt = gr.Textbox(
                label="Negative Prompt", 
                value=DEFAULT_NEGATIVE_PROMPT,
                lines=2
            )
            
            with gr.Accordion("Advanced Settings", open=False):
                num_steps = gr.Slider(minimum=5, maximum=100, value=50, step=1, label="Inference Steps")
                guidance_scale = gr.Slider(minimum=1.0, maximum=20.0, value=7.5, step=0.5, label="Guidance Scale")
                controlnet_scale = gr.Slider(minimum=0.0, maximum=1.0, value=0.9, step=0.05, label="ControlNet Scale")
                seed = gr.Number(value=-1, label="Seed (-1 for random)", precision=0)
                
            generate_btn = gr.Button("Generate RGB Image", variant="primary")
            
        with gr.Column():
            output_image = gr.Image(type="pil", label="Generated RGB Image")
            output_info = gr.Textbox(label="Generation Info", interactive=False)

    generate_btn.click(
        fn=generate_image,
        inputs=[input_image, prompt, negative_prompt, num_steps, guidance_scale, controlnet_scale, seed],
        outputs=[output_image, output_info]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
