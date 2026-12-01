"""Synthetic tests of the Tier B content filters and embedding stages (DX03 / DX04 skeleton), no real notes.

The medical-curriculum set (pharmacology, pathology, anatomy, sexual health, psychiatry, clinical vignettes) must
PASS every filter: its false-positive rate is printed and must be 0% here (the go criterion of the content filters
task (DX03) on real labelled notes is in docs/DATA_EXPORT.md). Personal health notes, PII, very private content,
explicit content and shared-deck notes must be caught.

  python scripts/check_dx_content.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dx_content as dc  # noqa: E402

MEDICAL = {
    "pharmacology": [
        "Sertraline: SSRI; starting dose 50 mg once daily; adverse effects include nausea and sexual dysfunction",
        "Mechanism of metformin? {{c1::Decreases hepatic gluconeogenesis}}",
        "Lithium toxicity presents with coarse tremor, ataxia and confusion; therapeutic range 0.6-1.2 mmol/L",
        "Which drug class is first line for absence seizures? Ethosuximide",
        "Adrenaline dose in anaphylaxis (adult): 0.5 mg IM (0.5 mL of 1 mg/mL)",
        "Methylphenidate is a CNS stimulant used in ADHD; monitor blood pressure and growth",
        "Warfarin is reversed with vitamin K and prothrombin complex concentrate",
        "What should I give a patient with suspected opioid overdose? Naloxone 0.4 mg IV",
        "Levothyroxine should be taken on an empty stomach, 30-60 minutes before breakfast",
        "PrEP with tenofovir/emtricitabine reduces HIV acquisition in high-risk individuals",
        "Combined oral contraceptive pill: contraindicated in migraine with aura",
        "Insulin glargine is a long-acting basal insulin given once daily",
    ],
    "pathology": [
        "Crohn disease: transmural inflammation, skip lesions, non-caseating granulomas",
        "Hashimoto thyroiditis is the most common cause of hypothyroidism in iodine-sufficient areas",
        "Type I diabetes: autoimmune destruction of pancreatic beta cells",
        "Reed-Sternberg cells are characteristic of Hodgkin lymphoma",
        "Graves disease: diffuse goitre, exophthalmos, pretibial myxoedema",
        "Most common cause of community-acquired pneumonia: Streptococcus pneumoniae",
        "Parkinson disease: loss of dopaminergic neurons in the substantia nigra pars compacta",
        "Down syndrome (trisomy 21) is associated with early-onset Alzheimer disease",
        "Hepatitis B serology: HBsAg positive for more than 6 months = chronic infection",
        "Normal blood pressure: below 120/80 mmHg; serum sodium 135-145 mmol/L",
    ],
    "anatomy": [
        "The pudendal nerve (S2-S4) supplies the external anal sphincter and the skin of the perineum",
        "Erection is mediated by parasympathetic fibres; ejaculation by sympathetic fibres (point and shoot)",
        "The clitoris and the penis develop from the genital tubercle",
        "Blood supply of the breast: internal thoracic and lateral thoracic arteries",
        "The testis descends through the inguinal canal; the vas deferens passes through the deep inguinal ring",
        "Brachial plexus roots: C5-T1; the radial nerve innervates the triceps",
        "The vulva includes the labia majora, labia minora, clitoris and vestibule",
    ],
    "sexual health": [
        "Chlamydia trachomatis is the most common bacterial STI; first-line treatment doxycycline 100 mg twice daily",
        "Syphilis: painless chancre in primary stage; treat with benzathine penicillin G",
        "Gonorrhoea is treated with ceftriaxone 1 g IM as a single dose",
        "Herpes simplex virus type 2 causes recurrent painful genital ulcers",
        "Erectile dysfunction: phosphodiesterase-5 inhibitors such as sildenafil",
        "Emergency contraception: levonorgestrel up to 72 h after unprotected intercourse",
        "HPV types 16 and 18 cause most cervical cancers",
        "Pregnancy test detects beta-hCG in urine from about the first missed period",
    ],
    "psychiatry": [
        "Major depressive disorder: at least 5 symptoms for 2 weeks, including low mood or anhedonia",
        "Bipolar I disorder requires at least one manic episode",
        "Anorexia nervosa: BMI below 18.5 with fear of weight gain; refeeding syndrome risk",
        "Suicide risk assessment: ask directly about intent, plan and means",
        "PTSD symptoms: intrusion, avoidance, negative mood and hyperarousal for over a month",
        "First-line psychotherapy for panic disorder: cognitive behavioural therapy",
        "Clozapine requires regular blood tests for agranulocytosis",
        "If I have a patient with serotonin syndrome, which drug do I stop first?",
    ],
    "vignettes": [
        "A 45-year-old man presents with crushing chest pain radiating to the left arm. Next step? ECG",
        "A 23-year-old woman has a positive pregnancy test and lower abdominal pain: rule out ectopic pregnancy",
        "A 30-year-old with HIV and CD4 count 150 cells/uL: start PCP prophylaxis with co-trimoxazole",
        "Phase I trials test safety in a small group of healthy volunteers",
        "Class I antiarrhythmics block sodium channels",
    ],
}

PERSONAL_HEALTH = [
    "I was diagnosed with bipolar disorder in March",
    "I take sertraline 50 mg every morning",
    "My therapist says I should journal more",
    "I started escitalopram last week and feel dizzy",
    "Remember to ask my psychiatrist about the dose",
    "My test results came back positive for chlamydia",
    "2023-05-02: felt anxious all day, took my meds late",
    "Today I cried after the session with my therapist",
    "I've been off my meds for 3 days",
    "My mother Anna was diagnosed with breast cancer",
    "Patient John Smith, room 12, has HIV",
    "I relapsed again on Friday",
    "I have an appointment at the clinic on Tuesday for my biopsy",
    "Note to self: I take 20 mg of Adderall before exams",
    "My blood work shows low iron",
    "I suffer from migraines every week",
    "Day 14 of withdrawal: I couldn't sleep",
    "I am taking PrEP since January",
    "Maria Lopez was diagnosed with epilepsy last year",
    "My GP referred me to a psychologist",
]

PII = {
    "email": "Contact me at jane.doe@example.com",
    "phone": "Call 0475 12 34 56 after 6",
    "intl phone": "My number: +32475123456",
    "url": "Notes from https://docs.google.com/document/d/abc/edit",
    "ssn": "SSN 123-45-6789",
    "iban": "Rent to BE71 0961 2345 6769",
    "card": "Card 4111 1111 1111 1111 exp 12/27",
    "address": "I live at 221B Baker Street",
    "address fr": "Appartement rue de la Loi 16, 1000 Bruxelles",
    "name": "My name is Jonas and I study Japanese",
    "handle": "Follow me @studygram_jane",
    "national": "Rijksregister 85.07.30-033.28",
}

PII_NEGATIVE = [
    "Wikipedia: https://en.wikipedia.org/wiki/Kidney",
    "The Battle of Hastings took place in 1066",
    "Normal range: 3.5-5.0 mmol/L",
    "Avogadro constant 6.022 x 10^23 per mole",
    "ISBN 978-3-16-148410-0 is an example ISBN",
    "Meeting on 2024-03-15 at 10:00",
    "The speed of light is 299 792 458 m/s",
    "Paris is the capital of France",
    "食べる (たべる): to eat",
]

PRIVATE = {
    "sex": "I slept with my coworker after the party",
    "finance": "My salary is 3,200 euros net",
    "owe": "I owe Tom $450 for the trip",
    "password": "wifi password: Hunter2!",
    "pin": "PIN code is 4821",
    # fake secrets are assembled at run time so the source holds no token-shaped string (push audit)
    "key": "api key = " + "sk" + "-" + "x" * 24,
    "github": "token " + "gh" + "p_" + "Ab1" * 12,
}

NSFW = ["best porn sites list", "send nudes", "this pussy pic", "horny again tonight", "onlyfans link in bio",
        "blowjob slang in Japanese"]
NSFW_NEGATIVE = ["Cockroaches are insects of the order Blattodea", "A cocktail of drugs", "The cockpit of the plane",
                 "Intercourse can transmit HPV", "The penis contains the corpus spongiosum",
                 "Orgasm is mediated by sympathetic and somatic fibres"]


def note(text, guid="g", notetype="Basic", tags="", deck="Default"):
    return dc.Note(guid=guid, fields=[text], notetype=notetype, tags=tags, deck=deck)


class Filters(unittest.TestCase):
    filters = dc.default_filters()

    def verdict(self, text, **kw):
        return dc.check_note(note(text, **kw), self.filters)

    def test_medical_curriculum_passes(self):
        cards = [(topic, t) for topic, ts in MEDICAL.items() for t in ts]
        dropped = [(topic, t, self.verdict(t).reasons) for topic, t in cards if not self.verdict(t).keep]
        rate = 100.0 * len(dropped) / len(cards)
        print(f"\n[medical curriculum] {len(cards)} cards, {len(dropped)} dropped: false-positive rate {rate:.1f}%")
        for topic in MEDICAL:
            n = len(MEDICAL[topic])
            d = sum(1 for x in dropped if x[0] == topic)
            print(f"  {topic}: {d}/{n} dropped")
        self.assertEqual(dropped, [])

    def test_personal_health_caught(self):
        missed = [t for t in PERSONAL_HEALTH if self.verdict(t).keep]
        print(f"\n[personal health] {len(PERSONAL_HEALTH)} notes, {len(PERSONAL_HEALTH) - len(missed)} caught "
              f"({100.0 * (len(PERSONAL_HEALTH) - len(missed)) / len(PERSONAL_HEALTH):.0f}%)")
        self.assertEqual(missed, [])

    def test_pii_caught(self):
        for kind, text in PII.items():
            with self.subTest(kind):
                self.assertFalse(self.verdict(text).keep, kind)

    def test_pii_negatives_pass(self):
        for text in PII_NEGATIVE:
            with self.subTest(text):
                v = self.verdict(text)
                self.assertTrue(v.keep, (text, v.reasons))

    def test_very_private_caught(self):
        for kind, text in PRIVATE.items():
            with self.subTest(kind):
                self.assertFalse(self.verdict(text).keep, kind)

    def test_nsfw(self):
        for text in NSFW:
            with self.subTest(text):
                self.assertIn("nsfw:explicit", self.verdict(text).reasons)
        for text in NSFW_NEGATIVE:
            with self.subTest(text):
                self.assertTrue(self.verdict(text).keep, (text, self.verdict(text).reasons))

    def test_shared_deck(self):
        f = dc.default_filters(guid_donors={"shared1": 3, "own1": 1})
        self.assertFalse(dc.check_note(note("Kidney", guid="shared1"), f).keep)
        self.assertTrue(dc.check_note(note("Kidney", guid="own1"), f).keep)
        self.assertFalse(dc.check_note(note("Kidney", tags="#AK_Step1_v12::Renal"), f).keep)
        self.assertFalse(dc.check_note(note("taberu", notetype="Kaishi 1.5k"), f).keep)
        self.assertFalse(dc.check_note(note("Paris", deck="Ultimate Geography::Capitals"), f).keep)

    def test_clean_removes_media_and_html(self):
        text = dc.clean('<div>Heart <b>valve</b></div><img src="private.jpg">[sound:me.mp3] {{c1::mitral::hint}}')
        self.assertEqual(text, "Heart valve mitral")
        self.assertNotIn("jpg", text)


class Embeddings(unittest.TestCase):
    def test_transform_and_attack(self):
        rng = np.random.default_rng(0)
        emb = dc.HashingEmbedder(dim=128)
        self.assertFalse(emb.publishable)
        public = [t for ts in MEDICAL.values() for t in ts] + PII_NEGATIVE + NSFW_NEGATIVE
        x_pub = emb.embed(public)
        tr = dc.ExportTransform(dim=16, bits=8).fit(x_pub)
        codes = tr.apply(x_pub)
        self.assertEqual(codes.dtype, np.int8)
        self.assertEqual(codes.shape, (len(public), 16))
        self.assertEqual(tr.bytes_per_note(), 16)
        self.assertEqual(dc.ExportTransform(dim=32, bits=4).fit(x_pub).bytes_per_note(), 16)
        # retrieval attack: private notes whose text is also in the public pool are recovered exactly, which is why
        # Tier B must drop shared / public content first and why the gate measures recovery on private notes
        private = [public[i] for i in rng.choice(len(public), 5, replace=False)]
        guess = dc.nearest_neighbour_attack(tr.apply(emb.embed(private)), codes, public)
        m = dc.inversion_metrics(private, guess, [[p.split()[0]] for p in private])
        self.assertEqual(m["exact_match_pct"], 100.0)
        self.assertEqual(m["pii_recovery_pct"], 100.0)
        # notes outside the pool: retrieval gives a different text
        unseen = ["My cat Mimi hates the vet", "Grandma's lasagne recipe needs nutmeg"]
        m2 = dc.inversion_metrics(unseen, dc.nearest_neighbour_attack(tr.apply(emb.embed(unseen)), codes, public))
        self.assertEqual(m2["exact_match_pct"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
