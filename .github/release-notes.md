# Blood test results are read as printed, or queried

Correction to **My blood test results**. A result printed with a thousands comma was misread: for example "1,200" was read as 1.2 and could be explained as low when it was high. Results such as "1,200", "1 200", ">2,000" and "<5", or with their unit, are now read correctly. A negative value, or a cell count printed per microlitre ("7,500" or "2,50,000"), is queried instead of being explained. Anything that cannot be read safely is shown back to the user and not explained.
Research and teaching demonstrator, not a medical device.
