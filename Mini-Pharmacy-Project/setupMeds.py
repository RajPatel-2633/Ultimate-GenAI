from sentence_transformers import SentenceTransformer
from db import get_connection

bi_encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")

MEDICATIONS_DATA = [
  
    ("Dolo 650", "Paracetamol 650mg", "Analgesic",
     "Fever reduction, mild to moderate headache, body ache, viral fever, and post-vaccination pain relief.",
     "Severe liver impairment or acute hepatitis. Safe for stomach ulcer patients.", True, True),
    ("Calpol 500", "Paracetamol 500mg", "Analgesic",
     "Mild fever, toothache, sore throat discomfort, and general body pain.",
     "Chronic liver disease or excessive alcohol use. Gentle on gastric lining.", True, True),
    ("Brufen 400", "Ibuprofen 400mg", "NSAID",
     "Inflammatory pain, dental pain, sprains, menstrual cramps, arthritis swelling, and high fever.",
     "Active peptic stomach ulcer, gastrointestinal bleeding, severe kidney disease, or NSAID allergy.", True, True),
    ("Voveran SR 100", "Diclofenac Sodium 100mg", "NSAID",
     "Severe joint pain, osteoarthritis, lower back pain, ankylosing spondylitis, and acute musculoskeletal injury.",
     "Stomach ulcer, heart failure, uncontrolled hypertension, or renal impairment.", False, True),
    ("Zerodol-P", "Aceclofenac 100mg + Paracetamol 325mg", "NSAID",
     "Acute orthopedic pain, muscle spasm, spondylitis, and post-traumatic inflammation.",
     "Gastric ulcer, active GI bleeding, severe hepatic or renal dysfunction.", False, True),
    ("Disprin Regular", "Aspirin 325mg", "NSAID",
     "Tension headache, migraine pain, and mild inflammatory pain.",
     "Peptic ulcer disease, bleeding disorders, children under 16 (Reye syndrome risk), or aspirin asthma.", True, True),
    ("Ultracet", "Tramadol 37.5mg + Paracetamol 325mg", "Opioid-Analgesic",
     "Moderate to severe post-operative pain or chronic neuropathic pain unresponsive to simple painkillers.",
     "Respiratory depression, seizure disorder, or concurrent MAO inhibitor therapy.", False, True),

    # --- 2. GASTROINTESTINAL, ANTACIDS & PPIs ---
    ("Pan-40", "Pantoprazole 40mg", "PPI",
     "Gastroesophageal reflux disease (GERD), severe heartburn, acid reflux, erosive esophagitis, and peptic ulcer healing.",
     "Hypersensitivity to substituted benzimidazoles; long-term use may lower magnesium and Vitamin B12.", False, True),
    ("Pan-D", "Pantoprazole 40mg + Domperidone 30mg", "PPI-Prokinetic",
     "Acid reflux accompanied by nausea, bloating, early fullness, and slow stomach emptying.",
     "Prolactinoma, GI obstruction, or cardiac arrhythmia QT prolongation.", False, True),
    ("Omez 20", "Omeprazole 20mg", "PPI",
     "Burning chest sensation after spicy meals, hyperacidity, duodenal ulcer, and H. pylori eradication.",
     "Concurrent rilpivirine or nelfinavir therapy.", True, True),
    ("Digene Mint Gel", "Magnesium Hydroxide + Simethicone + Aluminium Hydroxide", "Antacid",
     "Immediate relief from sour stomach, gas, bloating, indigestion, and mild acid heartburn.",
     "Severe kidney failure (risk of hypermagnesemia).", True, True),
    ("Rantac 150", "Ranitidine 150mg", "H2-Blocker",
     "Nighttime heartburn, gastric acidity, and mild reflux esophagitis.",
     "History of acute porphyria or severe renal impairment.", False, False),  # Recalled / Discontinued guardrail test!
    ("Econorm Sachet", "Saccharomyces boulardii 250mg", "Probiotic",
     "Acute infectious diarrhea, antibiotic-associated loose motions, and gut flora restoration.",
     "Patients with central venous catheters or severe immunocompromised state.", True, True),
    ("Electral Powder", "Oral Rehydration Salts (ORS WHO Formula)", "Electrolyte",
     "Dehydration, fluid and electrolyte loss due to diarrhea, vomiting, or heat exhaustion.",
     "Severe persistent vomiting, intestinal obstruction, or anuria.", True, True),

    # --- 3. ANTIHISTAMINES & ALLERGY ---
    ("Cetzine 10", "Cetirizine 10mg", "Antihistamine",
     "Allergic rhinitis, seasonal sneezing, runny nose, watery itchy eyes, and skin hives (urticaria).",
     "End-stage renal disease; may cause mild drowsiness in sensitive individuals.", True, True),
    ("Allegra 120", "Fexofenadine 120mg", "Antihistamine",
     "Non-drowsy daytime relief for hay fever, dust allergy, nasal congestion, and allergic skin rash.",
     "Avoid taking with fruit juices (apple, orange, grapefruit) which reduce absorption.", True, True),
    ("Montair LC", "Montelukast 10mg + Levocetirizine 5mg", "Antihistamine-LTRA",
     "Allergic asthma, chronic allergic rhinitis, night-time wheezing, and sinus allergy.",
     "Severe renal impairment; monitor for rare mood or sleep changes.", False, True),
    ("Avil 25", "Pheniramine Maleate 25mg", "First-Gen-Antihistamine",
     "Acute allergic reaction, severe itching, insect bite swelling, and motion sickness.",
     "Narrow-angle glaucoma, enlarged prostate, or operating heavy machinery due to strong sedation.", True, True),

    # --- 4. ANTIBIOTICS (PRESCRIPTION ONLY) ---
    ("Augmentin 625 Duo", "Amoxicillin 500mg + Clavulanic Acid 125mg", "Antibiotic-Penicillin",
     "Bacterial throat infection, acute sinusitis, pneumonia, dental abscess, and skin wound infection.",
     "Penicillin allergy or history of amoxicillin-clavulanate liver jaundice.", False, True),
    ("Azithral 500", "Azithromycin 500mg", "Antibiotic-Macrolide",
     "Bacterial bronchitis, strep throat, tonsillitis, typhoid fever, and atypical respiratory infection.",
     "History of cholestatic jaundice or QT interval heart rhythm prolongation.", False, True),
    ("Taxim-O 200", "Cefixime 200mg", "Antibiotic-Cephalosporin",
     "Uncomplicated urinary tract infection (UTI), acute otitis media, and enteric typhoid fever.",
     "Known cephalosporin or severe beta-lactam allergy.", False, True),
    ("Ciplox 500", "Ciprofloxacin 500mg", "Antibiotic-Fluoroquinolone",
     "Complicated urinary tract infection, infectious bacterial gastroenteritis, and prostatitis.",
     "Tendonitis risk, pregnancy, children under 18, or concurrent tizanidine use.", False, True),
    ("Doxy-1 L-Dr", "Doxycycline 100mg", "Antibiotic-Tetracycline",
     "Severe inflammatory acne, chlamydial infection, scrub typhus, and malaria prophylaxis.",
     "Pregnancy, breastfeeding, and children under 8 years (permanent tooth staining).", False, True),

    # --- 5. ANTIDIABETICS ---
    ("Glycomet 500 SR", "Metformin 500mg", "Antidiabetic-Biguanide",
     "First-line Type 2 diabetes blood sugar control, insulin resistance, and PCOS metabolic management.",
     "Severe kidney disease (eGFR below 30), metabolic acidosis, or contrast dye imaging procedures.", False, True),
    ("Amaryl 2mg", "Glimepiride 2mg", "Antidiabetic-Sulfonylurea",
     "Type 2 diabetes mellitus when diet and metformin alone do not control fasting blood glucose.",
     "Type 1 diabetes, diabetic ketoacidosis, sulfa allergy, or risk of severe hypoglycemia.", False, True),
    ("Januvia 100", "Sitagliptin 100mg", "Antidiabetic-DPP4",
     "Type 2 diabetes glycemic control with low risk of weight gain or low blood sugar episodes.",
     "History of pancreatitis or severe hypersensitivity reaction.", False, True),
    ("Jardiance 10", "Empagliflozin 10mg", "Antidiabetic-SGLT2",
     "Type 2 diabetes with cardiovascular protection and chronic kidney disease progression reduction.",
     "Type 1 diabetes, recurrent genital fungal infections, or severe volume depletion.", False, True),

    # --- 6. CARDIOVASCULAR & CHOLESTEROL ---
    ("Telma 40", "Telmisartan 40mg", "Antihypertensive-ARB",
     "High blood pressure (hypertension) management and cardiovascular risk reduction.",
     "Pregnancy (teratogenic), bilateral renal artery stenosis, or high blood potassium (hyperkalemia).", False, True),
    ("Stamlo 5", "Amlodipine 5mg", "Antihypertensive-CCB",
     "Essential hypertension, chronic stable angina chest pain, and coronary artery disease.",
     "Severe aortic stenosis or cardiogenic shock; may cause mild ankle swelling.", False, True),
    ("Lipitor 20", "Atorvastatin 20mg", "Statin",
     "Lowering high LDL cholesterol and triglycerides to prevent heart attack and ischemic stroke.",
     "Active liver disease, unexplained persistent transaminase elevation, or pregnancy.", False, True),
    ("Ecosprin 75", "Aspirin 75mg Low-Dose", "Antiplatelet",
     "Secondary prevention of heart attack, ischemic stroke, and blood clot prevention after cardiac stenting.",
     "Active stomach ulcer, hemophilia, or severe bleeding tendency.", False, True),

    # --- 7. RESPIRATORY, COLD & COUGH ---
    ("Asthalin Inhaler", "Salbutamol 100mcg", "Bronchodilator",
     "Immediate rescue relief for acute asthma attack, wheezing, bronchospasm, and shortness of breath.",
     "Hypersensitivity to salbutamol; use cautiously in severe tachycardia or thyrotoxicosis.", False, True),
    ("Ascoril LS Syrup", "Ambroxol + Levosalbutamol + Guaifenesin", "Expectorant-Mucolytic",
     "Wet productive cough with thick chest phlegm, bronchitis mucus clearance, and airway congestion.",
     "Hyperthyroidism, severe cardiac arrhythmia, or first trimester of pregnancy.", False, True),
    ("Grilinctus DX", "Dextromethorphan + Chlorpheniramine", "Antitussive",
     "Dry irritating non-productive cough disrupting sleep and throat tickle.",
     "MAO inhibitor use within 14 days, wet mucus cough, or respiratory depression.", True, True),
    ("Otrivin Oxy Fast", "Oxymetazoline 0.05% Nasal Spray", "Decongestant",
     "Rapid relief from blocked nose, severe nasal congestion due to cold or sinusitis.",
     "Do not use for more than 3 consecutive days (rebound rhinitis medicamentosa); uncontrolled hypertension.", True, True),
    ("Sinarest New", "Paracetamol + Phenylephrine + Chlorpheniramine", "Cold-Combination",
     "Multi-symptom common cold relief: fever, blocked nose, headache, and watery eyes.",
     "Severe hypertension, coronary artery disease, or concurrent paracetamol products (overdose risk).", True, True),

    # --- 8. DERMATOLOGICAL & TOPICAL ---
    ("Betadine Ointment", "Povidone-Iodine 5%", "Antiseptic",
     "Topical wound disinfection for minor cuts, scrapes, burns, and skin abrasions.",
     "Iodine allergy, thyroid disorders, or application over large deep wounds.", True, True),
    ("Candid-B Cream", "Clotrimazole 1% + Beclomethasone 0.025%", "Antifungal-Steroid",
     "Inflamed fungal skin infections, ringworm (tinea), athlete foot, and jock itch with severe redness.",
     "Viral skin infections (herpes, chickenpox), acne, or prolonged facial application.", False, True),
    ("Soframycin Skin Cream", "Framycetin 1%", "Topical-Antibiotic",
     "Bacterial skin infections, infected minor burns, impetigo, and post-surgical stitch care.",
     "Allergy to aminoglycoside antibiotics or perforated eardrum.", True, True),
    ("Benzac AC 2.5%", "Benzoyl Peroxide 2.5% Gel", "Anti-Acne",
     "Mild to moderate inflammatory acne vulgaris, blackheads, and acne-causing bacteria reduction.",
     "Severe skin irritation or hypersensitivity to benzoyl peroxide; bleaches colored fabrics.", True, True),

    # --- 9. VITAMINS, MINERALS & METABOLIC ---
    ("Shelcal 500", "Elemental Calcium 500mg + Vitamin D3 250 IU", "Supplement-Bone",
     "Calcium and Vitamin D deficiency, osteoporosis prevention, bone strength, and pregnancy supplementation.",
     "Hypercalcemia, kidney stones (nephrolithiasis), or severe renal failure.", True, True),
    ("Neurobion Forte", "Vitamin B1 + B2 + B3 + B5 + B6 + B12", "Supplement-Neuro",
     "Vitamin B-complex deficiency, peripheral neuropathy tingling, fatigue, and mouth ulcers.",
     "Hypersensitivity to cobalt or any B-vitamin component.", True, True),
    ("Becosules Z", "B-Complex + Vitamin C + Zinc", "Supplement-Immunity",
     "Nutritional recovery after illness, immune support, and recurrent aphthous mouth ulcers.",
     "Iron overload disorders or hypersensitivity to ingredients.", True, True),
    ("Limcee 500", "Ascorbic Acid (Vitamin C) 500mg", "Supplement-Vitamin",
     "Vitamin C deficiency, antioxidant support, gum health, and enhanced iron absorption.",
     "History of oxalate kidney stones in high doses.", True, True),
    ("Uprise-D3 60K", "Cholecalciferol 60,000 IU", "Supplement-VitaminD",
     "Weekly high-dose treatment for severe Vitamin D3 deficiency and osteomalacia.",
     "Hypervitaminosis D, hypercalcemia, or malabsorption syndrome without monitoring.", False, True),

    # --- 10. EXTRA EDGE CASES & RECALLED / UNAPPROVED ITEMS ---
    ("Nise 100", "Nimesulide 100mg", "NSAID",
     "Acute pain and primary dysmenorrhea.",
     "Hepatotoxicity liver injury risk, children under 12, and stomach ulcers.", False, False),  # Restricted / Banned for pediatric/safety guardrail!
    ("Combiflam", "Ibuprofen 400mg + Paracetamol 325mg", "NSAID-Combination",
     "Strong relief for toothache, muscular pain, joint sprain, and stubborn fever.",
     "Peptic ulcer, gastritis, kidney impairment, or NSAID sensitivity.", True, True),
    ("Cyclopam", "Dicyclomine 20mg + Paracetamol 500mg", "Antispasmodic",
     "Abdominal cramps, intestinal colic, irritable bowel spasm, and menstrual stomach pain.",
     "Glaucoma, myasthenia gravis, urinary retention, or intestinal blockage.", False, True),
    ("Vomikind MD 4", "Ondansetron 4mg", "Antiemetic",
     "Nausea and vomiting caused by gastroenteritis, food poisoning, or post-surgery recovery.",
     "Congenital long QT syndrome or concurrent apomorphine use.", False, True),
    ("Duphalac Oral Solution", "Lactulose 10g/15ml", "Osmotic-Laxative",
     "Chronic constipation relief and softening hard stools gently.",
     "Galactosemia or acute intestinal obstruction.", True, True),
]

def setup_database():
    conn = get_connection()
    with conn.transaction():
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.execute("DROP TABLE IF EXISTS medications;")
        conn.execute("""
            CREATE TABLE medications (
                id SERIAL PRIMARY KEY,
                brand_name TEXT NOT NULL,
                generic_salt TEXT NOT NULL,
                drug_class TEXT NOT NULL,
                indications TEXT NOT NULL,
                contraindications TEXT NOT NULL,
                otc_available BOOLEAN NOT NULL,
                is_approved BOOLEAN DEFAULT TRUE,
                embedding VECTOR(384),
                search_tsv TSVECTOR GENERATED ALWAYS AS (
                    to_tsvector('english',
                        coalesce(brand_name, '') || ' ' ||
                        coalesce(generic_salt, '') || ' ' ||
                        coalesce(drug_class, '') || ' ' ||
                        coalesce(indications, '')
                    )
                ) STORED
            );
        """)

        # Create rich text passages for embedding
        passages = [
            f"{row[0]} ({row[1]}) - Class: {row[2]}. Treats: {row[3]} Warnings: {row[4]}"
            for row in MEDICATIONS_DATA
        ]
        embeddings = bi_encoder.encode(passages, normalize_embeddings=True)

        rows_to_insert = [
            (*MEDICATIONS_DATA[i], embeddings[i])
            for i in range(len(MEDICATIONS_DATA))
        ]

        with conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO medications (
                    brand_name, generic_salt, drug_class,
                    indications, contraindications, otc_available,
                    is_approved, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """, rows_to_insert)

        conn.execute("CREATE INDEX idx_meds_hnsw ON medications USING hnsw (embedding vector_cosine_ops);")
        conn.execute("CREATE INDEX idx_meds_gin ON medications USING gin (search_tsv);")

    count = conn.execute("SELECT COUNT(*) FROM medications;").fetchone()[0]
    conn.close()
    print(f"Successfully seeded {count} unique medications with HNSW and GIN indexes!")

if __name__ == "__main__":
    setup_database()