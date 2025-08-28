from fastapi import FastAPI, UploadFile, Request, HTTPException, Form
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from io import BytesIO
import uuid
import os
import torch
import trimesh
from typing import Optional
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Setup FastAPI
app = FastAPI()
BASE_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE_DIR/"static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Configuration
UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

class ModelGenerator:
    def __init__(self, device="cuda"):
        self.device = device
        self.model_loaded = False
        self.cache_dir = r"D:\huggingface"  # Fixed path format
        try:
            from hy3dgen.rembg import BackgroundRemover
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
            self.rembg = BackgroundRemover()
            self.pipeline_class = Hunyuan3DDiTFlowMatchingPipeline
        except ImportError as e:
            logger.error(f"Import error: {e}")
            raise

    def load_model(self):
        """Load the Hunyuan3D model"""
        try:
            logger.info("Loading Hunyuan3D model...")
            
            # Load pipeline  #pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2') for more accurate model
            self.pipeline = self.pipeline_class.from_pretrained(
                'tencent/Hunyuan3D-2mini',
                subfolder='hunyuan3d-dit-v2-mini-turbo',
                use_safetensors=True,
                device=self.device,
                cache_dir=self.cache_dir
            )
            
            # Set surface extractor (new method)
            mc_algo = 'mc'  # Define mc_algo before using it
            try:
                from hy3dgen.shapegen.models.autoencoders import SurfaceExtractors
                self.pipeline.vae.surface_extractor = SurfaceExtractors[mc_algo]()
            except (ImportError, AttributeError):
                # Fallback to old method if new import fails
                self.pipeline.enable_flashvdm(mc_algo=mc_algo)
            
            self.model_loaded = True
            logger.info("Model successfully loaded")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.model_loaded = False
            raise

    def generate_3d_model(self, image_path):
        """Generate 3D model from image and return path to saved model file"""
        try:
            if not self.model_loaded:
                self.load_model()
            
            img = Image.open(image_path)
            img = self.rembg(img)
            
            # Generate the mesh with the pipeline
            mesh = self.pipeline(
                image=img,
                generator=torch.Generator(self.device).manual_seed(1234),
                octree_resolution=64,
                num_inference_steps=3,
                guidance_scale=4.0,
            )[0]  # Get the mesh object
            
            # Save output
            output_path = os.path.join(OUTPUT_DIR, f"{uuid.uuid4()}.glb")
            mesh.export(output_path)
            logger.info(f"Model saved to: {output_path}")
            
            if os.path.exists(output_path):
                logger.info("File exists!")
                return mesh  # Return the mesh object directly
            else:
                logger.error("Failed to save file!")
                raise Exception("Failed to save output file")
                
        except Exception as e:
            logger.error(f"Error generating 3D model: {e}", exc_info=True)
            raise  # Re-raise the exception after logging
        
# Initialize generator
device = "cuda" if torch.cuda.is_available() else "cpu"
try:
    generator = ModelGenerator(device=device)
except Exception as e:
    logger.error(f"Failed to initialize ModelGenerator: {e}")
    generator = None

@app.get("/", response_class=HTMLResponse)
async def home(request: Request, message: Optional[str] = None):
    """Home page with upload form"""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "message": message
    })

@app.post("/upload")
async def upload_image(
    file: UploadFile,
    format: str = Form("glb")
):
    """Handle image upload and generate 3D model in requested format"""
    try:
        if not generator:
            return JSONResponse(
                status_code=503, 
                content={"detail": "Service unavailable"}
            )

        # Validate file type
        if not file.content_type.startswith("image/"):
            return JSONResponse(
                status_code=400, 
                content={"detail": "Please upload an image file (JPEG, PNG)"}
            )

        # Read and validate image
        contents = await file.read()
        img = Image.open(BytesIO(contents))
        if max(img.size) < 512:
            return JSONResponse(
                status_code=400, 
                content={"detail": "For better results, please upload a higher resolution image (minimum 512px)"}
            )

        # Save uploaded file
        file_id = str(uuid.uuid4())
        upload_path = os.path.join(UPLOAD_DIR, f"{file_id}.jpg")
        img.save(upload_path)

        # Generate 3D model - returns a trimesh object
        mesh = generator.generate_3d_model(upload_path)
        
        # Supported export formats
        export_formats = {
            "glb": ("glb", "model/gltf-binary"),
            "obj": ("obj", "text/plain"),
            "stl": ("stl", "application/vnd.ms-pki.stl"),
            "ply": ("ply", "text/plain")
        }

        if format not in export_formats:
            raise HTTPException(status_code=400, detail=f"Unsupported format: {format}")

        # Convert to requested format
        output_path = os.path.join(OUTPUT_DIR, f"{file_id}.{format}")
        file_type, media_type = export_formats[format]
        mesh.export(output_path, file_type=file_type)

        return FileResponse(
            output_path,
            headers={"Content-Disposition": f"attachment; filename=model.{format}"},
            media_type=media_type
        )

    except Exception as e:
        logger.error(f"Error processing image: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Model generation failed: {str(e)}"}
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
     