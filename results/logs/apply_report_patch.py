import re
p = "scripts/ek_report.py"
s = open(p).read()
ns = {}
exec(open("results/logs/ek_report_step2.patch.py").read(), ns)
if "def step2" not in s:
    s = s.replace("\n\ndef main():", ns["STEP2"] + "\n\ndef main():", 1)
    s = s.replace('choices=["step1"]', 'choices=["step1", "step2", "trend", "batchcheck"]')
    s = s.replace('    p.add_argument("--round", default="")', '    p.add_argument("--round", default="")\n    p.add_argument("--size", type=int, default=640)\n    p.add_argument("--batch", type=int, default=4)')
    s = s.replace('''    if args.table == "step1":''', '''    if args.table == "step2":
        step2(args.size, args.batch)
    elif args.table == "trend":
        trend()
    elif args.table == "batchcheck":
        batchcheck()
    elif args.table == "step1":''')
    open(p, "w").write(s)
