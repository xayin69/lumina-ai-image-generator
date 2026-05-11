📘 Consepts:

1️⃣ Inference Steps

This controls:
how many denoising steps the diffusion model performs

More steps:
-slower
-sometimes more detailed

Fewer steps:
-faster
-lower quality sometimes

      Typical values:

       Steps	    Result
        10	       fast, rough
       20–30	   good balance
        50+	      slower, diminishing returns


2️⃣ Guidance Scale

This controls:
how strongly the model follows the prompt

Example:-

Low guidance:
more creative/random

High guidance:
more literal to prompt

        Typical values:

        Scale	Behavior
         3–5	creative
         7–8	balanced
         12+	overforced/weird


#DIFFERENCES BETWEEN GAN AND STABLE DIFFUSION 

Feature 	                                 GAN	                    Stable Diffusion
Architecture	                     Generator + Discriminator	        Noise removal process
Stability	                              Hard to train	                  Much more stable
Image Quality	                            Often lower	                    Very high
Text understanding	                           Harder	                    Excellent
Image editing	                               Difficult	                Excellent
Training difficulty	                           High	                       Easier fine-tuning
Modern industry use	                           Less common now	             Dominant
Beginner friendliness	                       Medium	                 Better with pretrained
Supports inpainting/editing	                   Limited	                   Built-in support


#Benefits of LoRA
Full UNet	                LoRA
huge VRAM	             lightweight
slow	                    fast
harder	                   easier
large checkpoints	    tiny checkpoints
risky	                   stable


THE MAIN CONCEPT :

Prompt
↓
Tokenizer
↓
Text embeddings
↓
Diffusion denoising
↓
Generated image

That’s the core of modern text-to-image AI systems.

📠 Utilities: 

#virtual environment: .\venv\Scripts\activate
#rUN STREAMLIT : streamlit run apps/streamlit_app.py

⬇️ Download / setup on a new device:

1. Install Python

   Recommended: Python 3.10 or newer.

2. Download the project

   Option A - Git:

   ```powershell
   git clone <your-repository-url>
   cd "Text-To-Image Gen"
   ```

   Option B - ZIP:

   Download the ZIP file, extract it, then open PowerShell inside the extracted
   project folder.

3. Create a virtual environment

   ```powershell
   python -m venv venv
   ```

4. Activate the virtual environment

   ```powershell
   .\venv\Scripts\activate
   ```

5. Install the required packages

   ```powershell
   pip install -r requirements.txt
   ```

6. Run Streamlit

   ```powershell
   streamlit run apps/streamlit_app.py
   ```

7. Open the app

   Streamlit will show a local link like:

   ```text
   http://localhost:8501
   ```

Project root example:

```powershell
(venv) PS C:\Users\user\OneDrive\Desktop\Text-To-Image Gen>
```

Notes:

- Run all commands from the project root folder.
- The first run may take time because Stable Diffusion models download from Hugging Face.
- For faster generation, use a device with an NVIDIA GPU and CUDA support.
