import pandas as pd


def transform_batch(batch_path):
   """
   Lecture + nettoyage
   """

   df = pd.read_csv(batch_path, low_memory=False)

   df.columns = [
       c.strip().replace(" ", "_")
       for c in df.columns
   ]

   # Respecter la limite PostgreSQL de 63 octets
   df.columns = [
       c.encode("utf-8")[:63].decode("utf-8", errors="ignore")
       for c in df.columns
   ]

   # Vérifier l'absence de noms dupliqués après troncature
   if df.columns.duplicated().any():
       raise ValueError(
           "Des noms de colonnes sont dupliqués après troncature PostgreSQL"
       )

   colonne_odd = (
       "Titre_ODD" if "Titre_ODD" in df.columns
       else "ODD" if "ODD" in df.columns
       else None
   )

   if colonne_odd is not None:

       def compter_odd(valeur):
           if pd.isna(valeur):
               return 0

           texte = str(valeur).strip()

           if not texte or texte.lower() == "non renseigné":
               return 0
           texte = texte.replace(
               "Industrie, innovation et infrastructure",
               "Industrie innovation et infrastructure"
           )

           texte = texte.replace(
               "Paix, justice et institutions efficaces",
               "Paix justice et institutions efficaces"
           )

           elements = [
               v.strip()
               for v in texte.split(",")
               if v.strip()
           ]

           return len(elements)

       df["nb_ODD"] = df[colonne_odd].apply(compter_odd)

   return df

