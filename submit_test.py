import os,sys,re,soka_client as C
u,h=C.get("/c/hybrid-2026/submit")
fields={"csrf":C.csrf(h),"algorithm":"Chain-Probe Gauss-Seidel System Identification + SLA-weighted Simulated Annealing",
"category":"hybrid","mode":(sys.argv[2] if len(sys.argv)>2 else "test"),"test_instance":sys.argv[1],
"idea":"Durasi aktual tiap task diidentifikasi lewat probe berantai: task dipindah satu per satu ke VM SMALL yang dibuat kritis dengan ballast, sehingga selisih fitness dua probe berurutan memberi panjang task itu. Panjang diselesaikan dengan Gauss-Seidel 1-D lalu dipoles Gauss-Newton memakai replika rumus fitness yang eksak. Setelah itu Simulated Annealing dijalankan pada model teridentifikasi, lalu urutan per VM diperbaiki dengan Moore-Hodgson.",
"budget_use":"Sekitar 1.15n FE untuk identifikasi (prior empiris dari estimasi sebagai titik awal), 2 FE untuk heuristik awal, sisanya hanya untuk memverifikasi hasil SA. Surrogate = replika rumus oracle dengan panjang hasil identifikasi, dipakai gratis untuk SA.",
"constraints_use":"RAM: semua move SA hanya ke VM eligible. Deadline: bobot SLA diperkuat 3x di objektif SA dan urutan per VM dioptimasi Moore-Hodgson. Cost cap dan deadline global masuk sebagai penalti lambda seperti oracle.",
"ai_use":"kode","ai_detail":"Asisten AI (Kiro) membantu merancang dan menulis sebagian besar kode solver; kelompok meninjau dan menguji di local judge.",
"pledge":"1"}
data=open("soka_id_sa.py","rb").read()
u,h=C.post("/c/hybrid-2026/submit",fields,{"file":("soka_id_sa.py",data)})
print(u); print(C.text(h)[:2500])
