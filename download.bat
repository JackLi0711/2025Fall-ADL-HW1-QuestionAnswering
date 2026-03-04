@echo off

REM Download datasets and pre-trained models
gdown --folder 1Y45hyPpJ2g9MAZm0hvhZDXlluuEQhkgp -O ./data --remaining-ok --no-check-certificate
gdown --folder 1-BFGlEGC9-oLPvQ893RM9oGf4GUP0h6L -O ./paragraph_selection --remaining-ok --no-check-certificate
gdown --folder 1Ii60app7lnIPmA7IFAJ01iwBUrriXz3r -O ./span_selection --remaining-ok --no-check-certificate
