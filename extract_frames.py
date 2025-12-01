import argparse
import cv2
import os
from pathlib import Path
from tqdm import tqdm
from utils.logging_utils import setup_logger

def extract_frames(video_path, output_dir, frame_rate=1, max_frames=None):
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        return 0
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps / frame_rate) if frame_rate > 0 else 1
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            frame_filename = output_dir / f"frame_{saved_count:06d}.jpg"
            cv2.imwrite(str(frame_filename), frame)
            saved_count += 1
            
            if max_frames and saved_count >= max_frames:
                break
        
        frame_count += 1
    
    cap.release()
    return saved_count

def process_videos(args):
    logger = setup_logger('extract_frames', args.log_file)
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return
    
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
    
    if args.recursive:
        video_files = [f for f in input_dir.rglob('*') if f.suffix.lower() in video_extensions]
    else:
        video_files = [f for f in input_dir.glob('*') if f.suffix.lower() in video_extensions]
    
    if not video_files:
        logger.warning(f"No video files found in {input_dir}")
        return
    
    logger.info(f"Found {len(video_files)} video files")
    logger.info(f"Frame rate: {args.frame_rate} fps")
    logger.info(f"Max frames per video: {args.max_frames if args.max_frames else 'unlimited'}")
    
    total_frames = 0
    
    for video_file in tqdm(video_files, desc='Processing videos'):
        if args.preserve_structure:
            relative_path = video_file.relative_to(input_dir)
            video_output_dir = output_dir / relative_path.parent / video_file.stem
        else:
            video_output_dir = output_dir / video_file.stem
        
        frames_saved = extract_frames(
            video_file,
            video_output_dir,
            frame_rate=args.frame_rate,
            max_frames=args.max_frames
        )
        
        total_frames += frames_saved
        logger.info(f"Extracted {frames_saved} frames from {video_file.name}")
    
    logger.info(f"\nExtraction complete!")
    logger.info(f"Total frames extracted: {total_frames}")
    logger.info(f"Output directory: {output_dir}")

def organize_dataset(args):
    logger = setup_logger('organize_dataset')
    
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    
    train_dir = output_dir / 'train'
    val_dir = output_dir / 'val'
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    import shutil
    import random
    
    random.seed(42)
    
    class_dirs = [d for d in source_dir.iterdir() if d.is_dir()]
    
    logger.info(f"Found {len(class_dirs)} classes")
    
    for class_dir in tqdm(class_dirs, desc='Organizing classes'):
        class_name = class_dir.name
        
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
        random.shuffle(images)
        
        split_idx = int(len(images) * args.train_split)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        train_class_dir = train_dir / class_name
        val_class_dir = val_dir / class_name
        train_class_dir.mkdir(exist_ok=True)
        val_class_dir.mkdir(exist_ok=True)
        
        for img in train_images:
            shutil.copy2(img, train_class_dir / img.name)
        
        for img in val_images:
            shutil.copy2(img, val_class_dir / img.name)
        
        logger.info(f"{class_name}: {len(train_images)} train, {len(val_images)} val")
    
    logger.info(f"\nDataset organized successfully!")
    logger.info(f"Train directory: {train_dir}")
    logger.info(f"Val directory: {val_dir}")

def main():
    parser = argparse.ArgumentParser(description='Extract frames from videos or organize dataset')
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    extract_parser = subparsers.add_parser('extract', help='Extract frames from videos')
    extract_parser.add_argument('--input_dir', type=str, required=True, help='Directory containing videos')
    extract_parser.add_argument('--output_dir', type=str, required=True, help='Directory to save frames')
    extract_parser.add_argument('--frame_rate', type=float, default=1.0, help='Frames per second to extract')
    extract_parser.add_argument('--max_frames', type=int, default=None, help='Maximum frames per video')
    extract_parser.add_argument('--recursive', action='store_true', help='Process videos recursively')
    extract_parser.add_argument('--preserve_structure', action='store_true', help='Preserve directory structure')
    extract_parser.add_argument('--log_file', type=str, default=None, help='Log file path')
    
    organize_parser = subparsers.add_parser('organize', help='Organize extracted frames into train/val split')
    organize_parser.add_argument('--source_dir', type=str, required=True, help='Directory with class folders')
    organize_parser.add_argument('--output_dir', type=str, required=True, help='Output directory for train/val')
    organize_parser.add_argument('--train_split', type=float, default=0.8, help='Train split ratio')
    
    args = parser.parse_args()
    
    if args.command == 'extract':
        process_videos(args)
    elif args.command == 'organize':
        organize_dataset(args)
    else:
        parser.print_help()

if __name__ == '__main__':
    main()
