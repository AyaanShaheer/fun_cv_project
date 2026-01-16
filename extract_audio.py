from moviepy.editor import VideoFileClip
import os

def extract_audio_from_video(video_path, audio_output_path):
    """Extract audio from video file"""
    print(f"🎵 Extracting audio from: {video_path}")
    
    try:
        video = VideoFileClip(video_path)
        
        if video.audio is None:
            print("⚠️ Warning: Video has no audio track!")
            return False
        
        video.audio.write_audiofile(audio_output_path, verbose=False, logger=None)
        video.close()
        
        print(f"✅ Audio extracted to: {audio_output_path}")
        return True
    
    except Exception as e:
        print(f"❌ Error extracting audio: {e}")
        return False

if __name__ == "__main__":
    video_path = "videos/sanjay_meme.mp4"
    audio_path = "videos/sanjay_meme_audio.mp3"
    
    if os.path.exists(video_path):
        extract_audio_from_video(video_path, audio_path)
    else:
        print(f"❌ Video not found: {video_path}")
