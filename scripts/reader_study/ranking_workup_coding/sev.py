import re
S3=r"carcinoma|cancer|malignan|sarcoma|lymphoma|leuk|metasta|myeloma|seminoma|melanoma|germ.?cell|yolk sac|choriocarcinoma|teratoma|wilms|neuroblastoma|tumou?r|infarction|septic|sepsis|endophthalmitis|panophthalmitis|perforat|ruptur|abscess|torsion|angle.?closure|pupillary block|thrombosis|hemorrhag|haemorrhag|necrotiz|cellulitis|mucormycosis|tubercul|mycobacter|bacterial keratitis|fungal keratitis|acanthamoeba|ischemi|occlusion|cholangitis|retinal detachment|giant cell arteritis|fournier|priapism|emphysematous|aneurysm|pseudoaneurysm|dissection|volvulus|obstruction|bladder exstrophy|in situ|microinvasion|invasion|malignant glaucoma|neovascular glaucoma|toxoplasm|endocarditis|herpes zoster|acute retinal necrosis|cytomegalovirus|cmv|necrotizing|gangren|hiv|syphilis|gonococcal|neisseria|hepatitis|cirrhosis|pheochromocytoma|cushing|cortisol excess|shock|injury|ligation|whipple|tropheryma"
S1=r"stress|side effect|irritable bowel|functional|caruncle|prolapse|hemangioma|condyloma|lichen|chalazion|hordeolum|blepharitis|dry eye|physiologic|normal|benign|simple cyst|varicocele|hydrocele|spermatocele|epididymal cyst|nsaid|caffeine|diet|lactose|constipation|hemorrhoid|anal fissure|accommodative|refractive|presbyopia|pinguecula|pterygium|conjunctivochalasis|allergic|viral conjunctivitis|adenovir|subconjunctival|floaters|posterior vitreous|pharmacologic mydriasis|adie|nocturia|overactive|stress incontinence|urge incontinence|cystocele|phimosis|balanitis|pearly|fordyce|gilbert|rotor|dubin|crigler|psychogenic|anxiety|drug|medication|anabolic|exercise"
def sev(t):
    s=t.lower()
    if re.search(S3,s): return 3
    if re.search(S1,s): return 1
    return 2
OVR = {  # hand overrides of the keyword tiers (3 can't-miss, 2 significant, 1 benign/self-limited)
 1: ["Hydatid of Morgagni torsion","Reactive atypia","Urothelial hyperplasia","Urothelial metaplasia","Resolved acute hepatitis B infection","Inactive chronic hepatitis B infection"],
 2: ["Acute hemorrhagic conjunctivitis","Bladder outlet obstruction","Biliary obstruction","Ureteropelvic junction obstruction","Extrahepatic portal venous obstruction",
     "Hepatitis A","Hepatitis B","Hepatitis E","Acute Hepatitis A","Acute hepatitis E","Acute hepatitis B infection","Active hepatitis A infection","Active chronic hepatitis B infection",
     "Cirrhosis","Liver cirrhosis","Primary biliary cirrhosis","Primary sclerosing cholangitis","Hepatic adenomatosis with background alcoholic cirrhosis",
     "Idiopathic orbital inflammatory syndrome (orbital pseudotumor)","Leydig cell tumor","Leydig cell tumour","Sertoli cell tumor","Granulosa cell tumour","Spermatocytic tumor","Spermatocytic tumour",
     "Sterile immune-mediated corneal infiltration secondary to chemical injury","Toxic anterior segment syndrome with iris injury","Urethral injury",
     "Traumatic preretinal hemorrhage","Hemorrhagic pigment epithelial detachment from retinal angiomatous proliferation","Peripheral exudative hemorrhagic chorioretinopathy",
     "Polypoidal choroidal vasculopathy causing submacular hemorrhage","Ruptured retinal arterial macroaneurysm causing submacular hemorrhage","Retinal macroaneurysm rupture",
     "Tumour-related lipid exudation complicating brachytherapy for choroidal melanoma","Posterior scleritis with secondary exudative retinal detachment",
     "Open-angle glaucoma secondary to endogenous cortisol excess","Cytomegalovirus anterior segment infection","Herpes zoster keratitis","Infected renal cyst with haemorrhagic degeneration",
     "Neisseria gonorrhoeae","Neisseria gonorrhoeae infection","Ureteral calculus"],
 3: ["Ca lung","Ca-Urinary bladder","Renal cell ca","Retinoblastoma","Bowen disease","Bleeding from oesophageal varices","Variceal gastrointestinal bleeding","Spontaneous bacterial peritonitis",
     "Bacteremia","Pancreatic transection","Anastomotic insufficiency","Kidney laceration","HELLP syndrome","Acute fatty liver in pregnancy","Hemolytic transfusion reaction","Methanol toxicity",
     "Hyperkalemia","Hypoglycemia","Over dosage of spinal anaesthetic agent","Overdosage of spinal anesthetic agent","Appendicitis","Varicella zoster retinitis",
     "Immune-recovery type infectious chorioretinitis from reactivated herpesvirus","Sympathetic ophthalmia of the injured eye","Pseudomonas keratitis","TB kidney",
     "Complex renal cyst with high-grade transformation in von Hippel-Lindau disease","Acute acquired comitant esotropia from intracranial disease"],
}
_O = {t: k for k, ts in OVR.items() for t in ts}
_base = sev
def sev(t):
    return _O.get(t, _base(t))
