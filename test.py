import re

s = "abc123-def45!@"

result = re.sub(r'\D', '', s)

print(result)  # 12345