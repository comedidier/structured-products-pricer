"""
Composition du CAC 40 : (nom de la société, ticker Yahoo Finance).

Composition en vigueur depuis la révision du 22 décembre 2025
(entrée d'Eiffage, sortie d'Edenred), vérifiée le 8 décembre 2026 sur Wikipedia.
L'indice est révisé chaque trimestre par Euronext : penser à mettre la liste à jour.

Les tickers Yahoo des actions cotées à Paris finissent par .PA.
Exception : ArcelorMittal n'a pas de cotation parisienne sur Yahoo,
on utilise sa cotation d'Amsterdam (MT.AS), elle aussi en euros.
"""

CAC40 = [
    ("Accor", "AC.PA"),
    ("Air Liquide", "AI.PA"),
    ("Airbus", "AIR.PA"),
    ("ArcelorMittal", "MT.AS"),
    ("AXA", "CS.PA"),
    ("BNP Paribas", "BNP.PA"),
    ("Bouygues", "EN.PA"),
    ("Bureau Veritas", "BVI.PA"),
    ("Capgemini", "CAP.PA"),
    ("Carrefour", "CA.PA"),
    ("Crédit Agricole", "ACA.PA"),
    ("Danone", "BN.PA"),
    ("Dassault Systèmes", "DSY.PA"),
    ("Eiffage", "FGR.PA"),
    ("Engie", "ENGI.PA"),
    ("EssilorLuxottica", "EL.PA"),
    ("Eurofins Scientific", "ERF.PA"),
    ("Euronext", "ENX.PA"),
    ("Hermès", "RMS.PA"),
    ("Kering", "KER.PA"),
    ("L'Oréal", "OR.PA"),
    ("Legrand", "LR.PA"),
    ("LVMH", "MC.PA"),
    ("Michelin", "ML.PA"),
    ("Orange", "ORA.PA"),
    ("Pernod Ricard", "RI.PA"),
    ("Publicis", "PUB.PA"),
    ("Renault", "RNO.PA"),
    ("Safran", "SAF.PA"),
    ("Saint-Gobain", "SGO.PA"),
    ("Sanofi", "SAN.PA"),
    ("Schneider Electric", "SU.PA"),
    ("Société Générale", "GLE.PA"),
    ("Stellantis", "STLAP.PA"),
    ("STMicroelectronics", "STMPA.PA"),
    ("Thales", "HO.PA"),
    ("TotalEnergies", "TTE.PA"),
    ("Unibail-Rodamco-Westfield", "URW.PA"),
    ("Veolia", "VIE.PA"),
    ("Vinci", "DG.PA"),
]
