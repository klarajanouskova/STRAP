#!/usr/bin/env python3
"""Walk one STRAP record field by field, with a note on what each field is for.

This is the record-format documentation in runnable form: point it at any
record and it prints every populated field, grouped the way the annotation is
structured — image, then objects, then the scene-level lists.

    python examples/inspect_record.py                       # bundled sample record
    python examples/inspect_record.py --config cc3m         # stream one from the Hub
    python examples/inspect_record.py --config datacomp --skip 3
    python examples/inspect_record.py --objects 2           # only the first 2 objects
"""
from __future__ import annotations

import argparse
from dataclasses import fields

from _shared import add_source_args, load_records, rule

from strap.images import box_to_pixels
from strap.schema import SALIENT_THRESHOLD, StrapObject, StrapRecord


def show_image_fields(record: StrapRecord) -> None:
    rule("IMAGE — identity, provenance, and the scene as a whole")
    print(f"""\
key                {record.key}   (whichever id this config carries)
tsv_index          {record.tsv_index}   (cc3m only: 0-based row in Train_GCC-training.tsv,
                   3,318,333 rows — the portable CC3M join key)
cc3m_wds_key       {record.cc3m_wds_key}   (cc3m only: key inside the AUTHORS' webdataset
                   build; your own download will not reproduce it — join on url instead)
uid                {record.uid}   (datacomp only: DataComp-1B sample uid)
url                {record.url}
                   present in both configs, and the join key that always works
width x height     {record.width} x {record.height}   (of the ORIGINAL image; boxes are
                   normalised, so multiply by whatever size you actually loaded)

original_caption   the caption that shipped with the source dataset, NOT annotator output:
                   {record.original_caption!r}

image_summary      one-sentence visual summary of the whole image:
                   {record.image_summary!r}

scene_context      the setting/environment, independent of any one object:
                   {record.scene_context!r}

objects            {len(record.objects)} annotated ({len(record.salient())} salient, i.e. \
salience >= {SALIENT_THRESHOLD})
interactions       {len(record.interactions)}
global_text        {len(record.global_text)} text spans not tied to one object
uncertain_items    {len(record.uncertain_items)} things the annotator could not name""")


def show_object(obj: StrapObject, record: StrapRecord) -> None:
    rule(f"OBJECT {obj.id} — {obj.basic_label!r}", "-")

    print("identity")
    print(f"  basic_label            {obj.basic_label!r}")
    print(f"                         the name most people reach for first: dog, chair, mug.")
    print(f"  brief_description      {obj.brief_description!r}")
    print(f"                         free text that separates THIS object from the others.")
    print(f"  salience               {obj.salience:.2f}   (1.0 = the subject, ~0.0 = background)")
    print(f"  count / group_id       {obj.count} / {obj.group_id}")
    print(f"                         count > 1 only for indistinguishable identical groups;")
    print(f"                         group_id links objects forming a natural group.")
    if obj.rendition:
        print(f"  rendition              {obj.rendition.medium!r} depicting {obj.rendition.depicts!r}")
        print(f"                         set when the object DEPICTS something (a statue of a")
        print(f"                         horse) rather than being it. basic_label is the medium.")

    print("\ngeometry — all coordinates normalised to [0, 1], origin top-left")
    print(f"  bounding_box           {tuple(round(v, 3) for v in obj.bounding_box)}   (x0, y0, x1, y1)")
    print(f"    in pixels            {box_to_pixels(obj.bounding_box, record.width, record.height)}")
    print(f"    normalised area      {obj.box_area:.4f}")
    print(f"  anchor_point           {tuple(round(v, 3) for v in obj.anchor_point)}   a point ON the")
    print(f"                         object's visible mass — useful for point-supervised tasks,")
    print(f"                         and reliable even where the box is loose.")
    print(f"  bounding_description   {obj.bounding_description!r}   (where it is, in words)")
    print(f"  visibility             {obj.visibility!r}")
    print(f"  occluded_by_id         {obj.occluded_by_id}   (id of whatever hides it, if any)")

    if obj.hierarchy is not None:
        h = obj.hierarchy
        print("\nhierarchy — the same object named at every granularity")
        print(f"  coarser_levels         {[(l.label, round(l.confidence, 2)) for l in h.coarser_levels]}")
        print(f"                         basic -> broadest.")
        print(f"  basic_confidence       {h.basic_confidence:.2f}")
        print(f"  finer_levels           {[(l.label, round(l.confidence, 2)) for l in h.finer_levels]}")
        print(f"                         basic -> most specific. Often empty.")
        print(f"  confidence_note        {h.confidence_note!r}")
        print(f"  -> all_labels()        {list(obj.all_labels())}")
        print(f"  -> label_ladder()      {list(obj.label_ladder())}   (basic + finer: what the")
        print(f"                         region sampler draws captions from)")
    else:
        print(f"\nhierarchy               None — salience < {SALIENT_THRESHOLD}, so the annotator")
        print( "                        filled in only the basic label and the box.")

    if obj.confusable_with:
        print("\nconfusable_with — classes it could be mistaken for, with the reasoning")
        print("                  (usually different classes, occasionally a correct, more specific")
        print("                  label; the source of hard negatives; empty for low-salience objects)")
        for c in obj.confusable_with:
            print(f"  {c.label!r}: {c.reason}")

    if obj.context_typicality is not None:
        ct = obj.context_typicality
        print(f"\ncontext_typicality      typical={ct.is_typical_context}  note={ct.context_note!r}")
        print( "                        whether it sits somewhere you'd expect to find it.")

    if obj.intrinsic_parts:
        print(f"\nintrinsic_parts         {list(obj.intrinsic_parts)}")
        print( "                        structural parts OF the object.")
    if obj.associated_items:
        print("\nassociated_items        things worn/carried/mounted on it — NOT parts.")
        for a in obj.associated_items:
            covers = f", covers {list(a.covers)}" if a.covers else ""
            ref = f", also annotated as object {a.object_id}" if a.object_id is not None else ""
            print(f"  {a.relation:<16} {a.item!r}{covers}{ref}")

    attrs = {
        f.name: value
        for f in fields(obj.attributes)
        if (value := getattr(obj.attributes, f.name))
    }
    if attrs:
        print("\nattributes              free-form appearance; every field optional")
        for name, value in attrs.items():
            print(f"  {name:<22} {value!r}")

    if obj.text_on_object:
        print("\ntext_on_object          readable text ON this object")
        for t in obj.text_on_object:
            print(f"  {t.text!r} at {t.location!r} (legibility: {t.legibility})")

    print(f"\nrecognition_requires_text     {obj.recognition_requires_text}")
    print(f"recognition_requires_context  {obj.recognition_requires_context}")
    print( "                        True means the object cannot be identified from its own")
    print( "                        pixels alone — worth excluding for crop-based training.")

    inter = record.interactions_of(obj.id)
    if inter:
        print("\ninteractions involving it")
        for i in inter:
            others = [x for x in i.object_ids if x != obj.id]
            names = ", ".join(f"{x} ({record.get(x).basic_label})" for x in others if record.find(x))
            print(f"  {i.kind!r} with {names or 'itself'}   directional={i.direction.is_directional}")


def show_scene_fields(record: StrapRecord) -> None:
    rule("SCENE — everything not attached to a single object")
    if record.interactions:
        print("interactions            relations between annotated objects")
        for i in record.interactions:
            names = ", ".join(
                f"{oid}:{record.get(oid).basic_label}" for oid in i.object_ids if record.find(oid)
            )
            arrow = ""
            if i.direction.is_directional and i.direction.from_object_id is not None:
                arrow = f"   {i.direction.from_object_id} -> {i.direction.to_object_id}"
            print(f"  {i.kind!r:<24} [{names}]{arrow}")
            if i.note:
                print(f"      note: {i.note}")
    else:
        print("interactions            (none)")

    if record.global_text:
        print("\nglobal_text             text in the image not tied to one object")
        for t in record.global_text:
            print(f"  {t.text!r} at {t.location!r} (legibility: {t.legibility})")
    else:
        print("\nglobal_text             (none)")

    if record.uncertain_items:
        print("\nuncertain_items         visible but not confidently named — the annotator's")
        print( "                        own record of what it could not do")
        for u in record.uncertain_items:
            print(f"  {u.description!r} could be {list(u.possible_classes)}: {u.reason}")
    else:
        print("\nuncertain_items         (none)")


def show_raw_note(record: StrapRecord) -> None:
    rule("annotation_json — the verbatim annotator output")
    if not record.raw:
        print("(not present in this record)")
        return
    obj = (record.raw.get("objects") or [{}])[0]
    print(f"""\
Kept for provenance. Same content as the columns above, but with the field names
the model emitted, which differ in three places:

  column  anchor_point / bounding_box     raw  location.anchor_point / .bounding_box
          -> {obj.get('location')}
  column  confusable_with[].label          raw  confusable_with[].class
  column  uncertain_items                  raw  uncertain_or_ambiguous_items

Prefer the columns. Reach for `record.raw` only for something the columns dropped.

  top-level raw keys: {list(record.raw)}""")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_source_args(parser)
    parser.add_argument(
        "--objects", type=int, default=None, help="show only the first N objects"
    )
    args = parser.parse_args()

    for record in load_records(args):
        show_image_fields(record)
        objects = record.objects[: args.objects] if args.objects else record.objects
        for obj in objects:
            show_object(obj, record)
        if len(objects) < len(record.objects):
            print(f"\n... {len(record.objects) - len(objects)} more objects (drop --objects to see them)")
        show_scene_fields(record)
        show_raw_note(record)


if __name__ == "__main__":
    main()
