# import subprocess
# import os
#
# # 使用 subprocess 模块执行 cURL GET 请求

# # subprocess.run(['curl', '-X', 'POST', 'https://stt.mct.com.tw/v1/transcriptions', '-H', 'X-API-Key: 4sbkcanpfCkkU5lUUJggjLHKoMls97r4WzCpsvZQt5A=', '-F', "file=@test_1.wav"])
# #
# # # 使用 os 模块执行 cURL GET 请求
# # os.system("curl https://apifox.com")

import requests
import os
import time
import json
files_folder = f"audio_data\\"
print(os.listdir(files_folder))

url = "https://stt.mct.com.tw/v1/transcriptions"
headers = {
    "X-API-Key": "4sbkcanpfCkkU5lUUJggjLHKoMls97r4WzCpsvZQt5A=",
}
final_str = ""
for file in os.listdir(files_folder):
    time1 = time.time()
    with open(f"{files_folder+file}", "rb") as f:
        files = {
            "file": (f"{files_folder+file}", f, "audio/wav")
        }

        response = requests.post(url, headers=headers, files=files)

        print(response.status_code)
        text = json.loads(response.text)
        print(text['text'])
        if response.status_code == 200:
            final_str += text['text'] + " | "
    time2 = time.time()
    print(f"Cost time: {time2-time1}")

print(final_str)