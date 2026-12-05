import asyncio
import os
import subprocess
import edge_tts
import torch
from diffusers import LTXPipeline
from diffusers.utils import export_to_video

# ==========================================
# ১. এখানে তোমার গল্প ও দৃশ্যগুলো লিখবে (যত খুশি যোগ করতে পারো)
# ==========================================
SCENES = [
    {
        "narration": "অন্ধকার রাতের নিস্তব্ধতা ভেঙে হঠাৎ একটা অদ্ভুত শব্দ শোনা গেল।",
        "prompt": "Cinematic dark night forest with thick fog, moonlight shining through tall trees, mysterious thriller atmosphere, 4k realistic, slow camera movement",
    },
    {
        "narration": "পুরনো সেই দরজাটা নিজে থেকেই ধীরে ধীরে খুলে যেতে লাগল।",
        "prompt": "Close up of an old rusty wooden door slowly creaking open into a dark room, dramatic shadows, horror movie lighting, 4k",
    },
    {
        "narration": "ভেতরে পা রাখতেই সে দেখল এক অবিশ্বাস্য দৃশ্য।",
        "prompt": "A glowing ancient artifact floating in the middle of a dark stone chamber, magical blue light particles, cinematic wide shot, 4k",
    }
]

VOICE = "bn-BD-PradeepNeural"  # পুরুষ কণ্ঠ (মেয়ে কণ্ঠ চাইলে: bn-BD-NabanitaNeural)
OUTPUT_DIR = "my_videos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

async def make_voice(text, file_path):
    communicate = edge_tts.Communicate(text, VOICE)
    await communicate.save(file_path)

def get_length(file_path):
    cmd = f'ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "{file_path}"'
    return float(subprocess.check_output(cmd, shell=True).decode().strip())

async def run_studio():
    print(">>> AI ভিডিও ইঞ্জিন চালু হচ্ছে...")
    # লো-মেমোরি অপটিমাইজেশনসহ মডেল লোড (পিসি ও কোল্যাব উভয়ের জন্য নিরাপদ)
    pipe = LTXPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload() 

    list_file = os.path.join(OUTPUT_DIR, "merge_list.txt")
    with open(list_file, "w", encoding="utf-8") as f:
        for i, scene in enumerate(SCENES):
            voice_path = os.path.join(OUTPUT_DIR, f"audio_{i}.mp3")
            raw_vid_path = os.path.join(OUTPUT_DIR, f"raw_{i}.mp4")
            final_clip_path = os.path.join(OUTPUT_DIR, f"scene_{i}.mp4")

            # চেকপয়েন্ট: যদি এই দৃশ্যটি আগে থেকেই তৈরি থাকে তবে স্কিপ করবে (বড় ভিডিওর জন্য)
            if os.path.exists(final_clip_path):
                print(f">>> দৃশ্য {i+1} আগে থেকেই তৈরি আছে, পরের ধাপে যাচ্ছি...")
                f.write(f"file 'scene_{i}.mp4'\n")
                continue

            print(f">>> [{i+1}/{len(SCENES)}] ভয়েসওভার তৈরি হচ্ছে...")
            await make_voice(scene["narration"], voice_path)
            duration = get_length(voice_path)

            # ভয়েসওভারের সময়ের সাথে মিলিয়ে ভিডিও ফ্রেম ঠিক করা
            frames = int(duration * 24) + 16
            frames = max(49, min(frames, 161))

            print(f">>> [{i+1}/{len(SCENES)}] টেক্সট থেকে AI ভিডিও তৈরি হচ্ছে...")
            video = pipe(
                prompt=scene["prompt"],
                negative_prompt="blurry, distorted, watermark, logo, text, bad quality",
                width=704,
                height=480,
                num_frames=frames,
                num_inference_steps=25,
            ).frames[0]
            export_to_video(video, raw_vid_path, fps=24)

            # ভিডিও এবং ভয়েসওভার একসাথে জোড়া লাগানো
            cmd = (
                f'ffmpeg -y -stream_loop -1 -i "{raw_vid_path}" -i "{voice_path}" '
                f'-c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "{final_clip_path}"'
            )
            subprocess.run(cmd, shell=True, check=True)
            f.write(f"file 'scene_{i}.mp4'\n")

    # সবগুলো দৃশ্য জুড়ে একটি সম্পূর্ণ ভিডিও বানানো
    final_movie = "FINAL_OUTPUT_VIDEO.mp4"
    concat_cmd = f'ffmpeg -y -f concat -safe 0 -i "{list_file}" -c copy "{final_movie}"'
    subprocess.run(concat_cmd, shell=True, check=True)
    print(f"\n সফল! তোমার সম্পূর্ণ ভিডিও তৈরি হয়ে গেছে: {final_movie}")

if __name__ == "__main__":
    asyncio.run(run_studio())
