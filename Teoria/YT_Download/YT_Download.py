import yt_dlp

url = 'https://youtu.be/cDuVtH0CZek?si=SX46v3IdU6grE919'

ydl_opts = {
    'format': 'bestvideo[height<=1080][ext=mp4]',
    'outtmpl': 'moto_india.mp4',
    'retries': 10,              # Reintentar 10 veces si falla
    'socket_timeout': 30,       # Esperar 30 segundos antes de dar timeout
}

try:
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
except Exception as e:
    print(f"Error fatal: {e}")