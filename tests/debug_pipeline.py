#!/usr/bin/env python3
"""Debug script to isolate the issue with black frames."""

from pathlib import Path
from PIL import Image
import torch

def check_image(image_path: Path) -> dict:
    """Check if an image is valid and not blank."""
    if not image_path.exists():
        return {"exists": False, "error": "File not found"}
    
    try:
        img = Image.open(image_path)
        img_array = list(img.getdata())
        
        # Check if image is completely black
        if img.mode == 'RGB':
            is_black = all(pixel == (0, 0, 0) for pixel in img_array[:100])
        else:
            is_black = all(pixel == 0 for pixel in img_array[:100])
        
        return {
            "exists": True,
            "size": img.size,
            "mode": img.mode,
            "is_black": is_black,
            "format": img.format,
            "sample_pixels": img_array[:5]
        }
    except Exception as e:
        return {"exists": True, "error": str(e)}


def test_wanai_generation():
    """Test WANAI image generation."""
    print("=" * 60)
    print("TEST 1: WANAI Image Generation")
    print("=" * 60)
    
    from studio.wanai import generate_image
    
    test_dir = Path("runs/debug_test")
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Simple test prompt
    test_image = test_dir / "test_wanai.png"
    
    print(f"\nGenerating test image to: {test_image}")
    print("Using simple prompt: 'a red apple on a table'")
    
    try:
        generate_image(
            prompt="a red apple on a table, photorealistic, 8k",
            out_path=test_image,
            negative="",
            steps=20,  # Fewer steps for quick test
            guidance=7.5,
            width=512,  # Smaller for faster test
            height=512,
            seed=42,
            high_quality=False,
            cinematic_mode=False,
        )
        
        # Check the result
        result = check_image(test_image)
        print(f"\nImage check result: {result}")
        
        if result.get("is_black"):
            print("❌ WARNING: Generated image is BLACK!")
            print("This indicates a WANAI generation issue.")
        else:
            print("✅ Image generated successfully!")
            
        return result
        
    except Exception as e:
        print(f"❌ ERROR during generation: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


def test_ken_burns():
    """Test Ken Burns animation."""
    print("\n" + "=" * 60)
    print("TEST 2: Ken Burns Animation")
    print("=" * 60)
    
    from studio.animate import ken_burns
    
    test_dir = Path("runs/debug_test")
    
    # First create a test image manually
    test_image = test_dir / "test_input.png"
    print(f"\nCreating test gradient image: {test_image}")
    
    # Create a simple gradient image
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (512, 512), color='blue')
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, 400, 400], fill='red')
    img.save(test_image)
    
    # Check input
    input_check = check_image(test_image)
    print(f"Input image check: {input_check}")
    
    # Try Ken Burns
    test_video = test_dir / "test_kenburns.mp4"
    print(f"\nAnimating with Ken Burns to: {test_video}")
    
    try:
        result = ken_burns(
            test_image,
            test_video,
            seconds=3,
            fps=24,
            zoom=1.1,
            high_quality=False,
        )
        
        if Path(result).exists():
            size = Path(result).stat().st_size
            print(f"✅ Video created: {result} (size: {size} bytes)")
            
            if size < 1000:
                print("❌ WARNING: Video file is very small, likely invalid!")
            else:
                print("✅ Video size looks reasonable")
        else:
            print(f"❌ Video file not created: {result}")
            
    except Exception as e:
        print(f"❌ ERROR during Ken Burns: {e}")
        import traceback
        traceback.print_exc()


def test_mps_device():
    """Test MPS device availability and functionality."""
    print("\n" + "=" * 60)
    print("TEST 3: MPS Device Check")
    print("=" * 60)
    
    print(f"PyTorch version: {torch.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"MPS built: {torch.backends.mps.is_built()}")
    
    if torch.backends.mps.is_available():
        try:
            # Test basic MPS operations
            device = torch.device("mps")
            x = torch.randn(100, 100, device=device)
            y = x @ x.T
            result = y.cpu().numpy()
            print(f"✅ MPS tensor operations working")
            print(f"   Test tensor mean: {result.mean():.4f}")
        except Exception as e:
            print(f"❌ MPS tensor operations failed: {e}")
    else:
        print("⚠️  MPS not available, will use CPU (slow!)")


def check_existing_outputs():
    """Check existing output files from failed runs."""
    print("\n" + "=" * 60)
    print("TEST 4: Check Existing Outputs")
    print("=" * 60)
    
    # Check common output directories
    dirs_to_check = [
        "runs/dino_island_ep1/images",
        "runs/dino_island_ep1/clips",
        "runs/test_dino_island/images",
        "runs/test_dino_island/clips",
        "runs/episode/images",
        "runs/episode/clips",
    ]
    
    for dir_path in dirs_to_check:
        path = Path(dir_path)
        if path.exists():
            print(f"\n📁 Checking: {dir_path}")
            
            # Check images
            images = list(path.glob("*.png")) + list(path.glob("*.jpg"))
            if images:
                print(f"   Found {len(images)} images")
                for img_path in images[:3]:  # Check first 3
                    result = check_image(img_path)
                    status = "❌ BLACK" if result.get("is_black") else "✅ OK"
                    print(f"   {status} {img_path.name}: {result}")
            
            # Check videos
            videos = list(path.glob("*.mp4"))
            if videos:
                print(f"   Found {len(videos)} videos")
                for vid_path in videos[:3]:
                    size = vid_path.stat().st_size
                    status = "❌ SMALL" if size < 1000 else "✅ OK"
                    print(f"   {status} {vid_path.name}: {size:,} bytes")


if __name__ == "__main__":
    print("🔍 Video Pipeline Diagnostic Tool\n")
    
    # Run all tests
    test_mps_device()
    test_wanai_generation()
    test_ken_burns()
    check_existing_outputs()
    
    print("\n" + "=" * 60)
    print("DIAGNOSIS COMPLETE")
    print("=" * 60)
    print("\nNext steps:")
    print("1. If WANAI images are black → MPS/WANAI compatibility issue")
    print("2. If images OK but videos black → Ken Burns/MoviePy issue")
    print("3. Review error messages above for specific fixes")