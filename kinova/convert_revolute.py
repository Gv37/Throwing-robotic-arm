import xml.etree.ElementTree as ET

INPUT  = "/home/guruubuntu/Downloads/j2n7s300_standalone(1).urdf"
OUTPUT = "/home/guruubuntu/Downloads/j2n7s300_fixed.urdf"

tree = ET.parse(INPUT)
root = tree.getroot()

count = 0
for joint in root.findall("joint"):
    if joint.attrib.get("type") == "continuous":
        joint.attrib["type"] = "revolute"
        limit = joint.find("limit")
        if limit is None:
            ET.SubElement(joint, "limit", effort="100", velocity="100",
                          lower="-6.28318", upper="6.28318")
        else:
            if "lower" not in limit.attrib:
                limit.attrib["lower"] = "-6.28318"
            if "upper" not in limit.attrib:
                limit.attrib["upper"] = "6.28318"
        count += 1
        print(f"Fixed: {joint.attrib['name']}")

tree.write(OUTPUT)
print(f"\nDone — {count} joints fixed. Saved to {OUTPUT}")