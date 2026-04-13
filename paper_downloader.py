import requests

url = input("Enter paper PDF link: ")

r = requests.get(url)

with open("paper.pdf", "wb") as f:
    f.write(r.content)

print("Paper downloaded")