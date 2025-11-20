import requests

url = "https://simso.pku.edu.cn/ssapi/stuaffair/epiVisitorAppt/saveSqxx"
params = {
    "_sk": "2401210501",
}
headers = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Connection": "keep-alive",
    "Content-Type": "application/json",
    "Origin": "https://simso.pku.edu.cn",
    "Referer": "https://simso.pku.edu.cn/pages/sadEpiVisitorAppt.html?_sk=2401210501",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36",
    "X-Requested-With": "XMLHttpRequest",
    "sec-ch-ua": '"Chromium";v="142", "Google Chrome";v="142", "Not_A Brand";v="99"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Linux"',
}

# 替换为最新的登录session
cookies = {
    "SESSION": "YWIzNWYyMzEtYjMzZS00MDFjLWI4NjItYTFjOWI2YmE1MGZj",
    "route": "fa316c5fcede5ebb2d8ee16ef05c76da",
    "sid": "ab35f231-b33e-401c-b862-a1c9b6ba50fc2401210501",
}
params["sid"] = cookies["sid"]

date = "20251121"
time = "15:00"
payload = {
    "lxdh": "15196740577",
    "yyrq": date,
    "yysj": time,
    "yyxm": "东侧门",
    "yysy": "朋友来访",
    "byyrxm": "漆佳",
    "byyrzjh": "510724200103070825",
    "byyrlxdh": "18781660964",
}


response = requests.post(
    url, params=params, headers=headers, cookies=cookies, json=payload, timeout=30
)
print("保存结果:")
print(response.status_code)
print(response.text)
print("--------------------------------")
response_json = response.json()
msg = response_json["msg"]
if msg != "success":
    print(f"保存失败: {msg}")
    exit(1)
sqxxid = response_json["row"]
# import time

# time.sleep(2)

# url = "https://simso.pku.edu.cn/ssapi/stuaffair/epiVisitorAppt/getSqxx"
# params["sqxxid"] = sqxxid

# response = requests.get(
#     url, params=params, headers=headers, cookies=cookies, timeout=30
# )
# print("获取结果:")
# print(response.status_code)
# response_json = response.json()
# print(response_json)
