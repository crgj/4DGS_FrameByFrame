import torch
try:
    import gsplat
    print("gsplat imported successfully")
    print(f"gsplat version: {gsplat.__version__}")
    
    # Minimal smoke test
    try:
        from gsplat import rasterization
        device = "cuda"
        xyz = torch.randn(10, 3, device=device)
        features = torch.randn(10, 3, device=device)
        viewmats = torch.eye(4, device=device).unsqueeze(0)
        Ks = torch.tensor([[1.0,0,0],[0,1.0,0],[0,0,1.0]], device=device).unsqueeze(0)
        
        print("Running minimal rasterization...")
        img, info = rasterization(xyz, features, viewmats, Ks, image_size=(64,64))
        print(f"Rasterization successful. Output shape: {img.shape}")
        print(f"Means2d shape: {info['means2d'].shape}")
    except Exception as e:
        print(f"Rasterization failed: {e}")

except ImportError as e:
    print(f"Failed to import gsplat: {e}")
