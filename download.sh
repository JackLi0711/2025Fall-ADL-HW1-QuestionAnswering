### Download from Google Drive folder

# Replace FOLDER_ID with your actual Google Drive folder ID
gdown --folder 1Y45hyPpJ2g9MAZm0hvhZDXlluuEQhkgp -O ./data --remaining-ok --no-check-certificate
gdown --folder 1-BFGlEGC9-oLPvQ893RM9oGf4GUP0h6L -O ./paragraph_selection --remaining-ok --no-check-certificate
gdown --folder 1Ii60app7lnIPmA7IFAJ01iwBUrriXz3r -O ./span_selection --remaining-ok --no-check-certificate

# Alternative method if you have the folder ID directly:
# gdown --folder FOLDER_ID -O ./

# If you want to download to a specific directory:
# gdown --folder FOLDER_ID -O ./Data/
