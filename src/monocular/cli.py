import argparse
import sys
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Monocular Object Distance and Dimension Estimation")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    run_parser = subparsers.add_parser("run", help="Run full pipeline")
    run_parser.add_argument("--image", required=True, help="Path to input image")
    run_parser.add_argument("--bbox", nargs=4, type=int, help="Bounding box [x1, y1, x2, y2]")
    run_parser.add_argument("--interactive", action="store_true", help="Select bounding box interactively")
    run_parser.add_argument("--device", default="auto", help="Device to use (cpu, cuda, auto)")
    run_parser.add_argument("--output", required=True, help="Output directory")

    depth_parser = subparsers.add_parser("depth", help="Run depth estimation only")
    depth_parser.add_argument("--image", required=True, help="Path to input image")
    depth_parser.add_argument("--device", default="auto", help="Device to use (cpu, cuda, auto)")
    depth_parser.add_argument("--output", required=True, help="Output directory")

    seg_parser = subparsers.add_parser("segment", help="Run segmentation only")
    seg_parser.add_argument("--image", required=True, help="Path to input image")
    seg_parser.add_argument("--bbox", nargs=4, type=int, help="Bounding box [x1, y1, x2, y2]")
    seg_parser.add_argument("--interactive", action="store_true", help="Select bounding box interactively")
    seg_parser.add_argument("--device", default="auto", help="Device to use (cpu, cuda, auto)")
    seg_parser.add_argument("--output", required=True, help="Output directory")

    subparsers.add_parser("doctor", help="Check environment and model dependencies")

    args = parser.parse_args()

    if args.command == "doctor":
        print("Checking environment...")
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
    elif args.command == "run":
        logger.info(f"Running full pipeline on {args.image}")
        from monocular.io.image_loader import load_image
        from monocular.vision.roi_selector import select_roi
        from monocular.pipeline import MonocularPipeline
        from monocular.geometry.camera import CameraIntrinsics
        
        img = load_image(args.image)
        bbox = args.bbox
        if args.interactive or not bbox:
            bbox = select_roi(img)
            if bbox:
                logger.info(f"Selected bbox: {bbox}")
            else:
                logger.error("No bbox selected. Exiting.")
                sys.exit(1)
                
        # Dummy intrinsics for testing
        intrinsics = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=img.shape[1]/2, cy=img.shape[0]/2)
        
        pipeline = MonocularPipeline(device=args.device)
        pipeline.load_models()
        report = pipeline.run_full(img, bbox, intrinsics, args.output)
        logger.info(f"Pipeline completed. Report saved to {args.output}/report.json")
        print(report)
        
    elif args.command == "depth":
        logger.info(f"Running depth estimation on {args.image}")
        from monocular.io.image_loader import load_image
        from monocular.pipeline import MonocularPipeline
        from monocular.io.result_writer import save_outputs
        
        img = load_image(args.image)
        pipeline = MonocularPipeline(device=args.device)
        pipeline.load_models(load_seg=False)
        depth_map, valid, meta, runtime = pipeline.run_depth(img)
        save_outputs(args.output, img, depth_map=depth_map, report={"depth_meta": meta, "runtime": runtime})
        logger.info("Done.")
        
    elif args.command == "segment":
        logger.info(f"Running segmentation on {args.image}")
        from monocular.io.image_loader import load_image
        from monocular.vision.roi_selector import select_roi
        from monocular.pipeline import MonocularPipeline
        from monocular.io.result_writer import save_outputs
        
        img = load_image(args.image)
        bbox = args.bbox
        if args.interactive or not bbox:
            bbox = select_roi(img)
            if not bbox:
                logger.error("No bbox selected.")
                sys.exit(1)
                
        pipeline = MonocularPipeline(device=args.device)
        pipeline.load_models(load_depth=False)
        mask, score, meta, runtime = pipeline.run_segmentation(img, bbox)
        save_outputs(args.output, img, mask=mask, report={"seg_meta": meta, "score": score, "runtime": runtime})
        logger.info("Done.")
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
